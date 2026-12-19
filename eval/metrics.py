"""Biometric FAR/FRR/EER, score fusion, and Market-1501 Rank-1 / mAP metrics (PRD §15)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FarFrrEerResult:
    eer: float
    eer_threshold: float
    far_at_threshold: float
    frr_at_threshold: float
    eval_threshold: float


@dataclass(frozen=True)
class ReidMetricsResult:
    rank1: float
    rank5: float
    map_score: float
    num_queries: int
    num_gallery: int


def compute_far_frr_eer(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    eval_threshold: float = 0.45,
    num_thresholds: int = 501,
) -> FarFrrEerResult:
    """Compute FAR, FRR at `eval_threshold`, and Equal Error Rate (EER) across thresholds."""
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        raise ValueError("Both genuine_scores and impostor_scores must be non-empty")

    gen = np.asarray(genuine_scores, dtype=np.float64)
    imp = np.asarray(impostor_scores, dtype=np.float64)

    far_at_th = float(np.mean(imp >= eval_threshold))
    frr_at_th = float(np.mean(gen < eval_threshold))

    lo = float(min(gen.min(), imp.min()) - 1e-4)
    hi = float(max(gen.max(), imp.max()) + 1e-4)
    thresholds = np.linspace(lo, hi, num_thresholds)

    # Vectorized sweep over thresholds
    fars = np.mean(imp[:, None] >= thresholds[None, :], axis=0)
    frrs = np.mean(gen[:, None] < thresholds[None, :], axis=0)

    diffs = np.abs(fars - frrs)
    idx = int(np.argmin(diffs))
    eer = float(0.5 * (fars[idx] + frrs[idx]))
    eer_th = float(thresholds[idx])

    return FarFrrEerResult(
        eer=eer,
        eer_threshold=eer_th,
        far_at_threshold=far_at_th,
        frr_at_threshold=frr_at_th,
        eval_threshold=eval_threshold,
    )


def fuse_scores_linear(
    face_scores: Sequence[float],
    fp_scores: Sequence[float],
    w_face: float = 0.6,
    w_fp: float = 0.4,
) -> list[float]:
    """Combine normalized face and fingerprint similarity scores with fixed linear weights."""
    if len(face_scores) != len(fp_scores):
        raise ValueError("face_scores and fp_scores must have identical length")
    total_w = w_face + w_fp
    if total_w <= 0:
        raise ValueError("Weights must sum to a positive value")
    nf = w_face / total_w
    np_ = w_fp / total_w
    return [float(nf * f + np_ * p) for f, p in zip(face_scores, fp_scores, strict=True)]


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    return mat / norms


def compute_rank1_map(
    query_feats: np.ndarray,
    query_pids: Sequence[int],
    query_camids: Sequence[int],
    gallery_feats: np.ndarray,
    gallery_pids: Sequence[int],
    gallery_camids: Sequence[int],
) -> ReidMetricsResult:
    """Compute Market-1501 Rank-1, Rank-5, and Mean Average Precision (mAP).

    Gallery samples sharing both `pid` AND `camid` with a query are excluded (standard protocol),
    as are junk distractors with `pid < 0`.
    """
    if len(query_pids) == 0 or len(gallery_pids) == 0:
        raise ValueError("Query and gallery sets must be non-empty")

    qf = _l2_normalize_rows(np.asarray(query_feats, dtype=np.float64))
    gf = _l2_normalize_rows(np.asarray(gallery_feats, dtype=np.float64))
    sim_matrix = qf @ gf.T

    g_pids = np.asarray(gallery_pids, dtype=np.int64)
    g_cams = np.asarray(gallery_camids, dtype=np.int64)

    aps: list[float] = []
    cmc_sum = np.zeros(len(g_pids), dtype=np.float64)
    valid_queries = 0

    for i, (q_pid, q_cam) in enumerate(zip(query_pids, query_camids, strict=True)):
        # Sort gallery descending by cosine similarity
        order = np.argsort(-sim_matrix[i])
        ordered_pids = g_pids[order]
        ordered_cams = g_cams[order]

        # Standard Market-1501 removal mask: junk (pid < 0) or same PID on same camera
        remove = (ordered_pids < 0) | ((ordered_pids == q_pid) & (ordered_cams == q_cam))
        keep = ~remove
        matches = (ordered_pids[keep] == q_pid).astype(np.float64)

        num_rel = int(matches.sum())
        if num_rel == 0:
            continue

        valid_queries += 1
        # CMC
        first_hit = int(np.argmax(matches))
        cmc_sum[first_hit:] += 1.0

        # Average Precision
        cum_hits = np.cumsum(matches)
        ranks = np.arange(1, len(matches) + 1, dtype=np.float64)
        precisions = cum_hits / ranks
        aps.append(float((precisions * matches).sum() / num_rel))

    if valid_queries == 0:
        raise ValueError("No valid queries with cross-camera positive matches in gallery")

    cmc = cmc_sum / valid_queries
    rank5_idx = min(4, len(cmc) - 1)
    return ReidMetricsResult(
        rank1=float(cmc[0]),
        rank5=float(cmc[rank5_idx]),
        map_score=float(np.mean(aps)),
        num_queries=valid_queries,
        num_gallery=len(g_pids),
    )
