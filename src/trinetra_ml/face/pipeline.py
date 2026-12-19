"""Complete Face Pipeline combining detection, quality gate, liveness, alignment, and matching."""

from __future__ import annotations

import uuid

import numpy as np

from trinetra_ml.face.detector import FaceDetector
from trinetra_ml.face.embedder import FaceEmbedder, align_face_112, average_embeddings
from trinetra_ml.face.liveness import FaceLivenessChecker
from trinetra_ml.face.quality import assess_face_quality
from trinetra_ml.gallery.face_gallery import FaceGallery
from trinetra_ml.protocol import EnrollResultEvent, FaceResultEvent


class FacePipeline:
    """Orchestrates face verification and multi-frame volunteer enrollment."""

    def __init__(
        self,
        detector: FaceDetector,
        embedder: FaceEmbedder,
        liveness: FaceLivenessChecker,
        gallery: FaceGallery,
        dup_threshold: float = 0.45,
    ) -> None:
        self.detector = detector
        self.embedder = embedder
        self.liveness = liveness
        self.gallery = gallery
        self.dup_threshold = dup_threshold

    def enroll_from_frames(
        self,
        voter_id: str,
        frames_bgr: list[np.ndarray],
        frames_required: int = 5,
    ) -> EnrollResultEvent:
        embeddings: list[np.ndarray] = []
        qualities: list[float] = []

        for frame in frames_bgr:
            faces = self.detector.detect(frame)
            if not faces:
                continue
            largest = faces[0]
            q = assess_face_quality(frame, largest.bbox, largest.landmarks)
            if not q.passed:
                continue
            aligned = align_face_112(frame, largest.landmarks)
            embeddings.append(self.embedder.embed(aligned))
            qualities.append(q.score)
            if len(embeddings) >= frames_required:
                break

        if not embeddings:
            return EnrollResultEvent(
                event_id=str(uuid.uuid4()),
                voter_id=voter_id,
                success=False,
                error="No quality-passing face frames captured during enrollment",
            )

        mean_emb = average_embeddings(embeddings)
        self.gallery.upsert(voter_id, mean_emb)
        return EnrollResultEvent(
            event_id=str(uuid.uuid4()),
            voter_id=voter_id,
            success=True,
            embedding=[float(x) for x in mean_emb.tolist()],
            quality=float(np.mean(qualities)),
        )

    def verify_from_frames(
        self,
        session_id: str,
        claimed_voter_id: str,
        frames_bgr: list[np.ndarray],
        track_id: str | None = None,
    ) -> FaceResultEvent:
        good_frames: list[np.ndarray] = []
        good_bboxes: list[tuple[float, float, float, float]] = []
        best_face = None
        best_frame = None
        best_quality = 0.0

        for frame in frames_bgr:
            faces = self.detector.detect(frame)
            if not faces:
                continue
            largest = faces[0]
            q = assess_face_quality(frame, largest.bbox, largest.landmarks)
            if not q.passed:
                continue
            good_frames.append(frame)
            good_bboxes.append(largest.bbox)
            if q.score >= best_quality:
                best_quality = q.score
                best_face = largest
                best_frame = frame

        if best_face is None or best_frame is None:
            return FaceResultEvent(
                event_id=str(uuid.uuid4()),
                session_id=session_id,
                claimed_voter_id=claimed_voter_id,
                face_score=0.0,
                liveness="uncertain",
                quality=0.0,
                duplicate_candidates=[],
                track_id=track_id,
            )

        live_res = self.liveness.check(good_frames, good_bboxes)
        aligned = align_face_112(best_frame, best_face.landmarks)
        probe_emb = self.embedder.embed(aligned)
        face_score, dups = self.gallery.verify(
            claimed_voter_id, probe_emb, dup_threshold=self.dup_threshold
        )

        return FaceResultEvent(
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            claimed_voter_id=claimed_voter_id,
            face_score=float(np.clip(face_score, -1.0, 1.0)),
            liveness=live_res.status,
            quality=float(best_quality),
            duplicate_candidates=dups,
            track_id=track_id,
        )
