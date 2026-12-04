import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from runs.gap_pose_graph.diagnose_bridge_headroom import (
    REPO, accumulate, interventions, load_skip_edges, metrics, motion_controls,
)
from src.refine_gap_translation import _se3_exp
from src.refine_tgsc_vo import refine_persistent_gap_bridge


class BridgeHeadroomTests(unittest.TestCase):
    def setUp(self):
        self.time = np.array([0., .1, .2, .5, .6, .7])
        self.steps = np.tile(np.eye(4), (5, 1, 1))
        self.steps[:, 0, 3] = [1, 1, 3, 1, 1]
        self.truth = accumulate(self.steps, np.eye(4))
        wrong = self.steps.copy()
        wrong[2] = _se3_exp(np.array([4., .5, 0., 0., 0., .1]))
        self.estimate = accumulate(wrong, np.eye(4))
        self.gap = np.array([False, False, True, False, False])

    def test_gap_oracle_only_changes_requested_relative_component(self):
        before = self.estimate.copy()
        variants = interventions(self.estimate, self.truth, self.gap, self.gap)
        original = np.linalg.solve(before[:-1], before[1:])
        for component in ("rotation", "translation", "direction", "magnitude"):
            out = variants[f"oracle_gap_{component}"]
            steps = np.linalg.solve(out[:-1], out[1:])
            np.testing.assert_allclose(steps[~self.gap], original[~self.gap], atol=1e-12)
            if component == "rotation":
                np.testing.assert_allclose(steps[:, :3, 3], original[:, :3, 3], atol=1e-12)
            else:
                np.testing.assert_allclose(steps[:, :3, :3], original[:, :3, :3], atol=1e-12)
        np.testing.assert_array_equal(before, self.estimate)
        np.testing.assert_allclose(variants["oracle_gap_se3"], self.truth, atol=1e-12)

    def test_direction_preserves_magnitude_and_magnitude_preserves_direction(self):
        variants = interventions(self.estimate, self.truth, self.gap, self.gap)
        original = np.linalg.solve(self.estimate[2], self.estimate[3])[:3, 3]
        direction = np.linalg.solve(variants["oracle_gap_direction"][2], variants["oracle_gap_direction"][3])[:3, 3]
        magnitude = np.linalg.solve(variants["oracle_gap_magnitude"][2], variants["oracle_gap_magnitude"][3])[:3, 3]
        self.assertAlmostEqual(np.linalg.norm(direction), np.linalg.norm(original))
        np.testing.assert_allclose(direction / np.linalg.norm(direction), [1, 0, 0], atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(magnitude), 3.)
        np.testing.assert_allclose(magnitude / 3., original / np.linalg.norm(original))

    def test_short_window_metrics_do_not_report_zero_drift(self):
        result = metrics(self.estimate, self.truth, self.gap)
        self.assertIsNone(result["t_rel_percent"])
        self.assertIsNone(result["r_rel_deg_per_100m"])
        self.assertEqual(result["segment_count"], 0)
        self.assertGreater(result["ATE_m"], 0)

    def test_metrics_are_invariant_to_world_coordinates(self):
        offset = _se3_exp(np.array([12., -5., 3., .3, .2, -.1]))
        a = metrics(self.estimate, self.truth, self.gap)
        b = metrics(offset @ self.estimate, offset @ self.truth, self.gap)
        for key in ("ATE_m", "gap_translation_m", "gap_rotation_deg"):
            self.assertAlmostEqual(a[key], b[key], places=10)

    def test_twist_control_recovers_constant_body_twist(self):
        velocity = np.array([1., 0., 5., 0., 1., 0.])
        steps = np.array([_se3_exp(velocity * dt) for dt in np.diff(self.time)])
        truth = accumulate(steps, np.eye(4))
        steps[2] = _se3_exp(np.array([2., 0., 1., 0., .1, 0.]))
        estimate = accumulate(steps, np.eye(4))
        bridge, rows = refine_persistent_gap_bridge(estimate, self.time, .1)
        result = motion_controls(estimate, self.time, bridge, rows)
        np.testing.assert_allclose(result["motion_constant_twist"], truth, atol=1e-12)

    def test_controls_leave_regular_steps_unchanged(self):
        bridge, rows = refine_persistent_gap_bridge(self.estimate, self.time, .1)
        original = np.linalg.solve(self.estimate[:-1], self.estimate[1:])
        for value in motion_controls(self.estimate, self.time, bridge, rows).values():
            steps = np.linalg.solve(value[:-1], value[1:])
            np.testing.assert_allclose(steps[~self.gap], original[~self.gap], atol=1e-12)

    def test_empty_gaps_do_not_produce_nan(self):
        gap = np.zeros(5, dtype=bool)
        result = metrics(self.truth, self.truth, gap)
        self.assertIsNone(result["gap_translation_m"])
        json.dumps(result, allow_nan=False)

    def test_skip_loader_orders_edges_and_rejects_stale_cache(self):
        kept = np.array([0, 1, 2, 5, 6, 7])
        pairs = np.array([[i, i + 2, 2, self.time[i + 2] - self.time[i]] for i in range(4)])
        edges = np.linalg.solve(self.truth[:-2], self.truth[2:])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edges.npz"
            np.savez(path, kept_frames=kept, pair_indices=pairs[::-1], predicted_edges=edges[::-1])
            np.testing.assert_allclose(load_skip_edges(path, kept, self.time), edges)
            with self.assertRaises(ValueError):
                load_skip_edges(path, kept + 1, self.time)
            with self.assertRaises(ValueError):
                load_skip_edges(path, kept, self.time * 2)
            np.savez(path, kept_frames=kept, pair_indices=np.concatenate([pairs, pairs[:1]]), predicted_edges=np.concatenate([edges, edges[:1]]))
            with self.assertRaises(ValueError):
                load_skip_edges(path, kept, self.time)

    def test_server_cache_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            condition = root / "trajectories/mask_00"
            for method, values in (("baseline", self.estimate), ("ground_truth", self.truth)):
                target = condition / method
                target.mkdir(parents=True)
                np.savetxt(target / "00.txt", values[:, :3].reshape(-1, 12))
            kept = np.array([0, 1, 2, 5, 6, 7])
            (condition / "kept_frames").mkdir()
            np.savetxt(condition / "kept_frames/00.txt", kept, fmt="%d")
            validation = root / "validation/KITTI_00_full_0/mask_00"
            validation.mkdir(parents=True)
            np.savetxt(validation / "timestamps_ns.txt", np.rint(self.time * 1e9).astype(np.int64), fmt="%d")
            pairs = np.array([[i, i + 2, 2, self.time[i + 2] - self.time[i]] for i in range(4)])
            np.savez(validation / "00_cycle_edges.npz", kept_frames=kept, pair_indices=pairs, predicted_edges=np.linalg.solve(self.estimate[:-2], self.estimate[2:]))
            command = [sys.executable, str(REPO / "runs/gap_pose_graph/diagnose_bridge_headroom.py"), "--condition-trajectories", str(root / "trajectories"), "--validation-root", str(root / "validation"), "--output", str(root / "result")]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((root / "result/report.json").read_text())
            self.assertEqual(report["attribution_reference"], "tgsc_v2")
            self.assertEqual(report["mean"]["tgsc_v2"]["cases"], 1)
            repeated = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("new output directory", repeated.stderr)


if __name__ == "__main__":
    unittest.main()
