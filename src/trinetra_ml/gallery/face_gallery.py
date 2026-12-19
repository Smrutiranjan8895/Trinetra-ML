"""In-memory normalized face embedding gallery for 1:1 and 1:N search."""

from __future__ import annotations

import threading

import numpy as np

from trinetra_ml.face.embedder import cosine_similarity, l2_normalize
from trinetra_ml.protocol import DuplicateCandidate


class FaceGallery:
    """Thread-safe gallery of enrolled voter face embeddings."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._templates: dict[str, np.ndarray] = {}

    def replace_all(self, entries: list[tuple[str, list[float]]]) -> int:
        with self._lock:
            self._templates = {
                voter_id: l2_normalize(np.asarray(vec, dtype=np.float32))
                for voter_id, vec in entries
            }
            return len(self._templates)

    def upsert(self, voter_id: str, embedding: np.ndarray) -> None:
        with self._lock:
            self._templates[voter_id] = l2_normalize(embedding)

    def count(self) -> int:
        with self._lock:
            return len(self._templates)

    def verify(
        self,
        claimed_voter_id: str,
        probe: np.ndarray,
        dup_threshold: float = 0.45,
        top_k: int = 3,
    ) -> tuple[float, list[DuplicateCandidate]]:
        probe_norm = l2_normalize(probe)
        with self._lock:
            claimed_vec = self._templates.get(claimed_voter_id)
            score_1to1 = cosine_similarity(probe_norm, claimed_vec) if claimed_vec is not None else 0.0

            duplicates: list[DuplicateCandidate] = []
            for voter_id, vec in self._templates.items():
                if voter_id == claimed_voter_id:
                    continue
                sim = cosine_similarity(probe_norm, vec)
                if sim >= dup_threshold:
                    duplicates.append(DuplicateCandidate(voter_id=voter_id, score=sim))

        duplicates.sort(key=lambda d: d.score, reverse=True)
        return score_1to1, duplicates[:top_k]
