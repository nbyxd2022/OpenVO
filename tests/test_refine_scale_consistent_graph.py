import unittest

import numpy as np

from src.refine_scale_consistent_graph import (
    normalized_cycle_translation_median,
    refine_scale_consistent_graph,
)


def straight_poses(count=12):
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = np.arange(count, dtype=float)
    return poses


def skip_edges(count, translation):
    edges = np.tile(np.eye(4), (count - 2, 1, 1))
    edges[:, 0, 3] = translation
    return edges


class ScaleConsistentGraphTests(unittest.TestCase):
    def test_normalized_cycle_score_is_dimensionless(self):
        poses = straight_poses()
        timestamps = np.arange(len(poses)) * 0.1
        score, count = normalized_cycle_translation_median(
            poses, skip_edges(len(poses), 1.9), timestamps, 0.1
        )
        scaled = poses.copy()
        scaled[:, :3, 3] *= 5.0
        scaled_score, scaled_count = normalized_cycle_translation_median(
            scaled, skip_edges(len(poses), 9.5), timestamps, 0.1
        )
        self.assertEqual(count, len(poses) - 2)
        self.assertEqual(scaled_count, count)
        self.assertAlmostEqual(score, 0.05)
        self.assertAlmostEqual(scaled_score, score)

    def test_safe_scale_disagreement_keeps_graph_path(self):
        poses = straight_poses()
        timestamps = np.arange(len(poses)) * 0.1
        refined, diagnostics = refine_scale_consistent_graph(
            poses,
            skip_edges(len(poses), 1.9),
            timestamps,
            0.1,
        )
        self.assertTrue(diagnostics["graph"]["accepted"])
        self.assertFalse(diagnostics["risk_fallback"])
        self.assertEqual(
            diagnostics["selected_mode"],
            "scale_consistent_graph_plus_gap_reanchor",
        )
        self.assertFalse(np.allclose(refined[:, :3, 3], poses[:, :3, 3]))

    def test_large_systematic_scale_disagreement_falls_back(self):
        poses = straight_poses()
        timestamps = np.arange(len(poses)) * 0.1
        refined, diagnostics = refine_scale_consistent_graph(
            poses,
            skip_edges(len(poses), 1.6),
            timestamps,
            0.1,
        )
        self.assertTrue(diagnostics["graph"]["accepted"])
        self.assertTrue(diagnostics["risk_fallback"])
        self.assertAlmostEqual(diagnostics["normalized_cycle_median"], 0.2)
        self.assertEqual(
            diagnostics["selected_mode"],
            "local_gap_reanchor_scale_fallback",
        )
        np.testing.assert_allclose(refined, poses)

    def test_invalid_threshold_is_rejected(self):
        poses = straight_poses()
        for value in (0.0, -0.1, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                refine_scale_consistent_graph(
                    poses,
                    skip_edges(len(poses), 1.9),
                    np.arange(len(poses)) * 0.1,
                    0.1,
                    normalized_cycle_threshold=value,
                )


if __name__ == "__main__":
    unittest.main()
