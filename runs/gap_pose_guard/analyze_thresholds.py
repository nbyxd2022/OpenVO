"""Rotation-threshold sensitivity for the frozen OpenVO GapGuard method."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import _rotation_vector, refine_gaps  # noqa: E402

datasets = {
    "development_04": (
        "04", args.work / "gap_length_sweep/results_corrected",
        "KITTI_04_missing_{missing}",
    ),
    "development_05": (
        "05", args.work / "gap_length_sweep/results_validation/05",
        "KITTI_05_600_missing_{missing}",
    ),
    "development_07": (
        "07", args.work / "gap_length_sweep/results_validation/07",
        "KITTI_07_0_missing_{missing}",
    ),
    "holdout_07_700": (
        "07", args.work / "gap_holdout/results",
        "KITTI_07_700_missing_{missing}",
    ),
    "holdout_05_405": (
        "05", args.work / "gap_pose_guard_holdout/05_405/results",
        "KITTI_05_405_missing_{missing}",
    ),
}
thresholds = (4.0, 6.0, 8.0, 10.0, 12.0)
report = {
    "frozen_threshold_deg": 8.0,
    "note": "Sensitivity analysis only; the 8 degree setting is not retuned.",
    "datasets": {},
}

for label, (sequence, root, pattern) in datasets.items():
    truth_all = load_poses(
        args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt"
    )
    dataset_report = {}
    for threshold in thresholds:
        direct_errors = []
        guarded_errors = []
        direct_ates = []
        guarded_ates = []
        applied_direct = []
        applied_guarded = []
        applied = 0
        for missing in range(2, 6):
            experiment = root / pattern.format(missing=missing)
            frames = np.loadtxt(
                experiment / "kept_frames.txt", dtype=int, ndmin=1
            )
            timestamp = np.loadtxt(
                experiment / "timestamps_ns.txt", dtype=np.int64, ndmin=1
            )
            time_s = (timestamp - timestamp[0]) * 1e-9
            observed = load_poses(
                experiment
                / f"published/KITTI_X/OpenVO/model_ep-022/{sequence}.txt"
            )
            corrected, diagnostics = refine_gaps(
                observed, time_s, 0.1, rotation_bridge_min_deg=threshold
            )
            guarded = corrected["gap_guard_6dof"]
            truth = truth_all[frames]
            gap = np.diff(frames) > 1
            truth_steps = np.linalg.solve(truth[:-1], truth[1:])
            observed_steps = np.linalg.solve(observed[:-1], observed[1:])
            guarded_steps = np.linalg.solve(guarded[:-1], guarded[1:])

            def rotation_errors(steps):
                residual = np.linalg.solve(truth_steps, steps)
                return np.degrees(np.asarray([
                    np.linalg.norm(_rotation_vector(matrix))
                    for matrix in residual[:, :3, :3]
                ]))

            observed_rotation = rotation_errors(observed_steps)
            guarded_rotation = rotation_errors(guarded_steps)
            direct_errors.extend(observed_rotation[gap])
            guarded_errors.extend(guarded_rotation[gap])
            applied_indices = [
                int(item[0]) for item in diagnostics if int(item[-1]) == 1
            ]
            applied += len(applied_indices)
            applied_direct.extend(observed_rotation[applied_indices])
            applied_guarded.extend(guarded_rotation[applied_indices])

            def ate(poses):
                estimate = np.linalg.solve(poses[0], poses)
                reference = np.linalg.solve(truth[0], truth)
                position = np.linalg.norm(
                    estimate[:, :3, 3] - reference[:, :3, 3], axis=1
                )
                return float(np.sqrt(np.mean(np.square(position))))

            direct_ates.append(ate(observed))
            guarded_ates.append(ate(guarded))

        applied_direct = np.asarray(applied_direct)
        applied_guarded = np.asarray(applied_guarded)
        dataset_report[str(int(threshold))] = {
            "rotation_bridge_count": applied,
            "gap_rotation_direct_mean_deg": float(np.mean(direct_errors)),
            "gap_rotation_guarded_mean_deg": float(np.mean(guarded_errors)),
            "ATE_direct_mean_m": float(np.mean(direct_ates)),
            "ATE_guarded_mean_m": float(np.mean(guarded_ates)),
            "applied_improved": int(np.sum(applied_guarded < applied_direct)),
            "applied_worsened": int(np.sum(applied_guarded > applied_direct)),
        }
    report["datasets"][label] = dataset_report

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
