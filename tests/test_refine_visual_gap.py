import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from runs.gap_pose_graph.validate_visual_gap import REPO, make_scene, errors
from runs.gap_pose_graph.run_visual_gap import load_observations
from src.refine_visual_gap import VisualGapConfig, refine_visual_gap, refine_visual_trajectory


class VisualGapTests(unittest.TestCase):
    def test_static_scene_improves_translation_and_rotation(self):
        bridge, prev, following, obs, truth = make_scene()
        unchanged = {key: value.copy() for key, value in obs.items()}
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertTrue(diag["accepted"], diag)
        self.assertLess(errors(output, truth)["translation_m"], .02)
        self.assertLess(errors(output, truth)["rotation_deg"], .05)
        np.testing.assert_allclose(output[:3, :3].T @ output[:3, :3], np.eye(3), atol=1e-12)
        for key in obs:
            np.testing.assert_array_equal(obs[key], unchanged[key])

    def test_shared_depth_bias_is_calibrated_on_regular_step(self):
        bridge, prev, following, obs, truth = make_scene(scenario="depth_scale_bias")
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertTrue(diag["accepted"], diag)
        self.assertAlmostEqual(diag["depth_scale"], 1 / 1.4, delta=.02)
        self.assertLess(errors(output, truth)["translation_m"], .02)

    def test_rotation_only_keeps_translation_exact(self):
        bridge, prev, following, obs, truth = make_scene()
        bridge[:3, 3] = truth[:3, 3]
        output, diag = refine_visual_gap(bridge, prev, following, obs, mode="rotation_only")
        self.assertTrue(diag["accepted"], diag)
        np.testing.assert_array_equal(output[:3, 3], bridge[:3, 3])
        self.assertLess(errors(output, truth)["rotation_deg"], .05)

    def test_length_only_keeps_rotation_exact(self):
        bridge, prev, following, obs, truth = make_scene()
        bridge[:3, :3] = truth[:3, :3]
        output, diag = refine_visual_gap(bridge, prev, following, obs, mode="length_only")
        self.assertTrue(diag["accepted"], diag)
        np.testing.assert_array_equal(output[:3, :3], bridge[:3, :3])
        self.assertLess(errors(output, truth)["translation_m"], .02)

    def test_twenty_percent_mismatch_outliers(self):
        bridge, prev, following, obs, truth = make_scene(scenario="outliers")
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertTrue(diag["accepted"], diag)
        self.assertLess(errors(output, truth)["translation_m"], .03)
        self.assertLess(errors(output, truth)["rotation_deg"], .1)

    def test_degeneracies_fall_back_exactly(self):
        for scenario in ("low_parallax", "poor_coverage", "inconsistent_depth", "perfect_bridge"):
            with self.subTest(scenario=scenario):
                bridge, prev, following, obs, _ = make_scene(scenario=scenario)
                output, diag = refine_visual_gap(bridge, prev, following, obs)
                self.assertFalse(diag["accepted"], diag)
                np.testing.assert_array_equal(output, bridge)

    def test_near_zero_translation_keeps_bridge(self):
        bridge, prev, following, obs, _ = make_scene()
        bridge[:3, 3] = 0
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertEqual(diag["reason"], "near_zero_bridge_translation")
        np.testing.assert_array_equal(output, bridge)

    def test_bad_depth_is_filtered_and_insufficient_tracks_reported(self):
        bridge, prev, following, obs, _ = make_scene()
        obs["depth_source_m"][:] = np.nan
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertEqual(diag["reason"], "insufficient_tracks")
        np.testing.assert_array_equal(output, bridge)

    def test_validation_tracks_can_veto_fitted_update(self):
        bridge, prev, following, obs, _ = make_scene()
        valid = np.ones(len(obs["source_uv"]), dtype=bool)
        for key in ("source_uv", "previous_uv", "target_uv", "next_uv"):
            valid &= ((obs[key] >= 0) & (obs[key] < [800, 480])).all(axis=1)
        indices = np.flatnonzero(valid)
        split = np.random.default_rng(0).permutation(len(indices))
        # Perturb precisely the held-out tracks AFTER the common visibility
        # filter, and keep them in-frame so the split itself remains unchanged.
        held_out = indices[split[::4]]
        for key in ("target_uv", "next_uv"):
            obs[key][held_out, 0] += np.where(obs[key][held_out, 0] < 400, 25, -25)
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertFalse(diag["accepted"], diag)
        np.testing.assert_array_equal(output, bridge)

    def test_information_gate_uses_visual_information(self):
        bridge, prev, following, obs, _ = make_scene()
        output, diag = refine_visual_gap(bridge, prev, following, obs,
                                        config=VisualGapConfig(min_information_singular_value=1e9))
        self.assertEqual(diag["reason"], "unobservable_visual_update")
        np.testing.assert_array_equal(output, bridge)

    def test_large_correction_is_rejected(self):
        bridge, prev, following, obs, truth = make_scene()
        bridge[:3, 3] = truth[:3, 3] * .3
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertFalse(diag["accepted"], diag)
        np.testing.assert_array_equal(output, bridge)

    def test_invalid_contract_is_an_error_not_a_silent_fallback(self):
        bridge, prev, following, obs, _ = make_scene()
        obs["K"][0, 0] = 0
        with self.assertRaises(ValueError):
            refine_visual_gap(bridge, prev, following, obs)
        for kw in ({"min_tracks": 2}, {"max_length_ratio": 1}, {"pixel_sigma": np.nan}, {"max_nfev": 1.5}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                VisualGapConfig(**kw)

    def test_known_dynamic_failure_is_not_hidden(self):
        bridge, prev, following, obs, truth = make_scene(scenario="coherent_dynamic")
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertTrue(diag["accepted"], diag)
        self.assertGreater(errors(output, truth)["translation_m"], errors(bridge, truth)["translation_m"])

    def test_metric_scale_is_inherited_not_recovered_from_ground_truth(self):
        bridge, prev, following, obs, truth = make_scene(scenario="regular_scale_bias")
        output, diag = refine_visual_gap(bridge, prev, following, obs)
        self.assertTrue(diag["accepted"], diag)
        self.assertAlmostEqual(np.linalg.norm(output[:3, 3]) / np.linalg.norm(truth[:3, 3]), 1.1, delta=.02)

    def test_trajectory_preserves_regular_steps_and_persists_gap_update(self):
        bridge, prev, following, obs, truth = make_scene()
        poses = np.array([np.eye(4), prev, prev @ bridge, prev @ bridge @ following])
        output, rows = refine_visual_trajectory(poses, [0, .1, .5, .6], .1, {1: obs})
        self.assertTrue(rows[0]["accepted"], rows)
        steps = np.linalg.solve(output[:-1], output[1:])
        np.testing.assert_allclose(steps[[0, 2]], [prev, following], atol=1e-12)
        self.assertLess(errors(steps[1], truth)["translation_m"], .02)
        self.assertGreater(np.linalg.norm(output[-1] - poses[-1]), .1)

    def test_no_observations_and_clean_sequences_are_exact_noops(self):
        bridge, prev, following, _, _ = make_scene()
        poses = np.array([np.eye(4), prev, prev @ bridge, prev @ bridge @ following])
        for times in ([0, .1, .2, .3], [0, .1, .5, .6]):
            output, rows = refine_visual_trajectory(poses, times, .1, {})
            np.testing.assert_array_equal(output, poses)
            self.assertTrue(all(row["reason"] == "missing_observations" for row in rows))

    def test_adjacent_gaps_are_not_silently_interpolated(self):
        poses = np.tile(np.eye(4), (5, 1, 1))
        output, rows = refine_visual_trajectory(poses, [0, .1, .4, .7, .8], .1, {})
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["reason"] == "unsupported_neighboring_intervals" for row in rows))
        np.testing.assert_array_equal(output, poses)

    def test_cli_round_trip_and_stale_cache_rejection(self):
        bridge, prev, following, obs, _ = make_scene()
        poses = np.array([np.eye(4), prev, prev @ bridge, prev @ bridge @ following])
        ns = np.array([0, 100000000, 500000000, 600000000], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savetxt(root / "poses.txt", poses[:, :3].reshape(-1, 12))
            np.savetxt(root / "timestamps.txt", ns, fmt="%d")
            np.savez(root / "gap.npz", timestamps_ns=ns, **obs)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"schema": "openvo.visual_gap.v1", "observations": [{"gap_index": 1, "path": "gap.npz"}]}))
            command = [sys.executable, str(REPO / "runs/gap_pose_graph/run_visual_gap.py"),
                       "--poses", str(root / "poses.txt"), "--timestamps-ns", str(root / "timestamps.txt"),
                       "--observations", str(manifest), "--output", str(root / "result")]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            diagnostics = json.loads((root / "result/diagnostics.json").read_text())
            self.assertEqual(diagnostics["accepted_count"], 1)
            self.assertEqual(np.loadtxt(root / "result/refined.txt").shape, (4, 12))
            with self.assertRaises(ValueError):
                load_observations(manifest, ns + 1)
            again = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)

    def test_exporter_help_does_not_require_opencv(self):
        run = subprocess.run([sys.executable, str(REPO / "runs/gap_pose_graph/prepare_visual_gap_observations.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("--depth-units-per-meter", run.stdout)


if __name__ == "__main__":
    unittest.main()
