import unittest

import numpy as np

from src.refine_tgsc_vo import (
    refine_persistent_gap_bridge,
    refine_tgsc_vo,
)


def poses_with_one_missing_frame():
    poses = np.tile(np.eye(4), (8, 1, 1))
    # The direct gap says 3 m over 0.2 s, while both neighboring regular
    # increments say 1 m per 0.1 s.  The two-sided bridge should use 2 m.
    poses[:, 0, 3] = [0.0, 1.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    timestamps = np.asarray([0.0, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    return poses, timestamps


def skip_edges(poses, translation=2.0):
    edges = np.tile(np.eye(4), (len(poses) - 2, 1, 1))
    edges[:, 0, 3] = translation
    return edges


class PersistentGapBridgeTests(unittest.TestCase):
    def test_single_missing_frame_is_bridged_and_persisted(self):
        poses, timestamps = poses_with_one_missing_frame()
        refined, diagnostics = refine_persistent_gap_bridge(
            poses, timestamps, 0.1
        )

        self.assertEqual(len(diagnostics), 1)
        self.assertAlmostEqual(refined[2, 0, 3], 3.0)
        self.assertAlmostEqual(refined[-1, 0, 3], 8.0)

    def test_regular_post_gap_relative_steps_are_unchanged(self):
        poses, timestamps = poses_with_one_missing_frame()
        refined, _ = refine_persistent_gap_bridge(poses, timestamps, 0.1)

        original_steps = np.linalg.solve(poses[2:-1], poses[3:])
        refined_steps = np.linalg.solve(refined[2:-1], refined[3:])
        np.testing.assert_allclose(refined_steps, original_steps, atol=1e-12)

    def test_scale_risk_never_uses_graph_before_persistent_bridge(self):
        poses, timestamps = poses_with_one_missing_frame()
        # A 20% systematic skip-edge scale disagreement is over the frozen
        # 10% graph-safety threshold, so TGSC must bridge the baseline path.
        refined, diagnostics = refine_tgsc_vo(
            poses,
            skip_edges(poses, translation=1.6),
            timestamps,
            0.1,
        )

        self.assertTrue(diagnostics["scale_risk"])
        self.assertNotEqual(
            diagnostics["selected_mode"],
            "scale_consistent_graph_plus_persistent_gap_bridge",
        )
        self.assertAlmostEqual(refined[2, 0, 3], 3.0)


if __name__ == "__main__":
    unittest.main()
