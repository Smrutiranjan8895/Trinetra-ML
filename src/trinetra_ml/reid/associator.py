"""Cross-camera global P-label association with rolling embeddings and topology gating (TRD §9.1)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from trinetra_ml.face.embedder import cosine_similarity, l2_normalize
from trinetra_ml.protocol import CameraZone

# Minimum travel time (seconds) between distinct zones to block physically impossible jumps.
MIN_ZONE_TRAVEL_S: dict[tuple[CameraZone, CameraZone], float] = {
    ("ENTRY", "EXIT"): 5.0,
    ("QUEUE", "EXIT"): 4.0,
    ("ENTRY", "VOTING_ENTRY"): 3.0,
}

# Transitions that are never plausible directly except via normal forward/re-appearance flow.
PLAUSIBLE_ZONE_TRANSITIONS: set[tuple[CameraZone, CameraZone]] = {
    ("ENTRY", "QUEUE"),
    ("ENTRY", "PRE_VERIFICATION"),
    ("ENTRY", "FACE_STATION"),
    ("ENTRY", "EXIT"),
    ("QUEUE", "PRE_VERIFICATION"),
    ("QUEUE", "FACE_STATION"),
    ("QUEUE", "VOTING_ENTRY"),  # bypass attempt must still be trackable!
    ("QUEUE", "EXIT"),
    ("PRE_VERIFICATION", "FACE_STATION"),
    ("PRE_VERIFICATION", "VOTING_ENTRY"),
    ("FACE_STATION", "VOTING_ENTRY"),
    ("FACE_STATION", "EXIT"),
    ("VOTING_ENTRY", "EXIT"),
    ("EXIT", "ENTRY"),
    ("EXIT", "QUEUE"),
    ("EXIT", "PRE_VERIFICATION"),
    ("EXIT", "FACE_STATION"),
    ("EXIT", "VOTING_ENTRY"),
}


def is_topology_plausible(
    prev_zone: CameraZone,
    curr_zone: CameraZone,
    dt_s: float,
    t_gap_max_s: float,
    exited: bool,
) -> bool:
    """Validate cross-camera spatial & temporal plausibility."""
    if dt_s < 0:
        return False

    # Exited tracks remain eligible in gallery until end-of-day for re-entry detection.
    if not exited and dt_s > t_gap_max_s:
        return False

    if prev_zone == curr_zone:
        return True

    if prev_zone == "UNASSIGNED" or curr_zone == "UNASSIGNED":
        return True

    min_dt = MIN_ZONE_TRAVEL_S.get((prev_zone, curr_zone), 0.0)
    if dt_s < min_dt:
        return False

    if (prev_zone, curr_zone) in PLAUSIBLE_ZONE_TRANSITIONS:
        return True

    # Allow backward walk inside verification area (e.g. FACE_STATION -> QUEUE) within gap
    if prev_zone in {"QUEUE", "PRE_VERIFICATION", "FACE_STATION"} and curr_zone in {
        "ENTRY",
        "QUEUE",
        "PRE_VERIFICATION",
        "FACE_STATION",
    }:
        return True

    return exited


@dataclass
class GlobalTrack:
    global_track_id: str
    last_camera_id: str
    last_zone: CameraZone
    last_seen_s: float
    embeddings: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=10))
    mean_embedding: np.ndarray | None = None
    exited: bool = False

    def add_embedding(self, vec: np.ndarray) -> None:
        self.embeddings.append(l2_normalize(vec))
        stacked = np.stack(list(self.embeddings), axis=0)
        self.mean_embedding = l2_normalize(np.mean(stacked, axis=0))


class GlobalTrackAssociator:
    """Maintains anonymous P1, P2... labels across cameras using rolling embeddings + topology gate."""

    def __init__(
        self,
        t_assoc: float = 0.60,
        t_margin: float = 0.05,
        t_gap_max_s: float = 120.0,
        rolling_window: int = 10,
        min_crops_for_match: int = 3,
    ) -> None:
        self.t_assoc = t_assoc
        self.t_margin = t_margin
        self.t_gap_max_s = t_gap_max_s
        self.rolling_window = rolling_window
        self.min_crops_for_match = max(1, min_crops_for_match)

        self._next_p_num = 1
        self._global_tracks: dict[str, GlobalTrack] = {}
        self._local_to_global: dict[tuple[str, int], str] = {}
        self._local_crop_buffers: dict[tuple[str, int], list[np.ndarray]] = {}

    def reset(self) -> None:
        self._next_p_num = 1
        self._global_tracks.clear()
        self._local_to_global.clear()
        self._local_crop_buffers.clear()

    def get_track(self, global_track_id: str) -> GlobalTrack | None:
        return self._global_tracks.get(global_track_id)

    def get_global_id_for_local(self, camera_id: str, local_track_id: int) -> str | None:
        return self._local_to_global.get((camera_id, local_track_id))

    def observe(
        self,
        camera_id: str,
        zone: CameraZone,
        local_track_id: int,
        embedding: np.ndarray,
        ts_s: float,
    ) -> tuple[str, float]:
        """
        Update or associate a local camera track with a global P-label.
        Returns (global_track_id, similarity_score).
        """
        key = (camera_id, local_track_id)
        norm_emb = l2_normalize(embedding)

        # Already linked local track in this camera: update rolling mean & return
        existing_gid = self._local_to_global.get(key)
        if existing_gid and existing_gid in self._global_tracks:
            gt = self._global_tracks[existing_gid]
            sim = (
                cosine_similarity(norm_emb, gt.mean_embedding)
                if gt.mean_embedding is not None
                else 1.0
            )
            gt.add_embedding(norm_emb)
            gt.last_camera_id = camera_id
            gt.last_zone = zone
            gt.last_seen_s = ts_s
            if zone == "EXIT":
                gt.exited = True
            return existing_gid, sim

        # Accumulate min_crops_for_match before creating/associating global P-label
        buf = self._local_crop_buffers.setdefault(key, [])
        buf.append(norm_emb)
        if len(buf) < self.min_crops_for_match:
            # Tentative P-label not yet ready; wait for enough crops unless min_crops_for_match == 1
            return "", 0.0

        probe_mean = l2_normalize(np.mean(np.stack(buf, axis=0), axis=0))

        # Rank topology-plausible global tracks from other cameras (or previously exited)
        scored: list[tuple[float, str]] = []
        for gid, gt in self._global_tracks.items():
            if gt.mean_embedding is None:
                continue
            if gt.last_camera_id == camera_id and not gt.exited:
                # Same camera different local ID could be re-detection after brief drop
                dt_s = ts_s - gt.last_seen_s
                if dt_s > self.t_gap_max_s:
                    continue
            else:
                dt_s = ts_s - gt.last_seen_s
                if not is_topology_plausible(
                    gt.last_zone, zone, dt_s, self.t_gap_max_s, gt.exited
                ):
                    continue

            sim = cosine_similarity(probe_mean, gt.mean_embedding)
            scored.append((sim, gid))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_sim, best_gid = scored[0] if scored else (0.0, "")
        second_sim = scored[1][0] if len(scored) > 1 else -1.0

        accepted = (
            bool(best_gid)
            and best_sim >= self.t_assoc
            and (len(scored) == 1 or (best_sim - second_sim) >= self.t_margin)
        )

        if accepted:
            gt = self._global_tracks[best_gid]
            for vec in buf:
                gt.add_embedding(vec)
            gt.last_camera_id = camera_id
            gt.last_zone = zone
            gt.last_seen_s = ts_s
            if zone == "EXIT":
                gt.exited = True
            self._local_to_global[key] = best_gid
            self._local_crop_buffers.pop(key, None)
            return best_gid, float(best_sim)

        # Create a brand new anonymous P-label
        new_gid = f"P{self._next_p_num}"
        self._next_p_num += 1
        gt = GlobalTrack(
            global_track_id=new_gid,
            last_camera_id=camera_id,
            last_zone=zone,
            last_seen_s=ts_s,
            embeddings=deque(maxlen=self.rolling_window),
            exited=(zone == "EXIT"),
        )
        for vec in buf:
            gt.add_embedding(vec)
        self._global_tracks[new_gid] = gt
        self._local_to_global[key] = new_gid
        self._local_crop_buffers.pop(key, None)
        return new_gid, 1.0
