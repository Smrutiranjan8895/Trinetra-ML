"""Unit tests for Phase 5 quantitative evaluation metrics (PRD §15)."""

from __future__ import annotations

import unittest

import numpy as np

from eval.metrics import compute_far_frr_eer, compute_rank1_map, fuse_scores_linear


class EvalMetricsTests(unittest.TestCase):
    def test_far_frr_eer_separated_vs_overlapping(self) -> None:
        # Cleanly separated distributions => EER == 0.0
        perfect = compute_far_frr_eer([0.85, 0.90, 0.95], [0.10, 0.15, 0.20], eval_threshold=0.50)
        self.assertEqual(perfect.eer, 0.0)
        self.assertEqual(perfect.far_at_threshold, 0.0)
        self.assertEqual(perfect.frr_at_threshold, 0.0)

        # Overlapping distributions => EER between 0 and 0.5
        overlap = compute_far_frr_eer(
            [0.40, 0.55, 0.70, 0.80],
            [0.20, 0.35, 0.50, 0.65],
            eval_threshold=0.50,
        )
        self.assertGreater(overlap.eer, 0.0)
        self.assertLessEqual(overlap.eer, 0.5)

    def test_score_fusion_reduces_or_matches_eer(self) -> None:
        face_gen = [0.42, 0.55, 0.68, 0.74, 0.82]
        face_imp = [0.22, 0.31, 0.45, 0.52, 0.38]
        fp_gen = [0.85, 0.80, 0.75, 0.90, 0.88]
        fp_imp = [0.18, 0.25, 0.20, 0.15, 0.22]

        face_only = compute_far_frr_eer(face_gen, face_imp, eval_threshold=0.50)
        fused = compute_far_frr_eer(
            fuse_scores_linear(face_gen, fp_gen, w_face=0.5, w_fp=0.5),
            fuse_scores_linear(face_imp, fp_imp, w_face=0.5, w_fp=0.5),
            eval_threshold=0.50,
        )
        self.assertLessEqual(fused.eer, face_only.eer)

    def test_rank1_map_market1501_protocol_excludes_same_cam_and_junk(self) -> None:
        q_feats = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        q_pids = [1, 2]
        q_cams = [1, 1]

        # Gallery includes:
        # - same pid+same cam (excluded)
        # - junk pid=-1 (excluded)
        # - true cross-camera positives at top cosine match
        g_feats = np.array(
            [
                [1.0, 0.0],   # pid 1 cam 1 (excluded)
                [0.99, 0.01], # pid -1 cam 2 (junk, excluded)
                [0.95, 0.05], # pid 1 cam 2 (true cross-cam match!)
                [0.05, 0.95], # pid 2 cam 2 (true cross-cam match!)
                [0.50, 0.50], # pid 3 cam 3
            ],
            dtype=np.float32,
        )
        g_pids = [1, -1, 1, 2, 3]
        g_cams = [1, 2, 2, 2, 3]

        res = compute_rank1_map(q_feats, q_pids, q_cams, g_feats, g_pids, g_cams)
        self.assertEqual(res.num_queries, 2)
        self.assertAlmostEqual(res.rank1, 1.0)
        self.assertAlmostEqual(res.map_score, 1.0)


if __name__ == "__main__":
    unittest.main()
