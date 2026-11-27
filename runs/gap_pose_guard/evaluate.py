"""Evaluate translation-only and selective 6-DoF OpenVO gap guards."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def summarize(values):
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import _rotation_vector, refine_gaps  # noqa: E402


def metrics(estimate, truth, dropped):
    estimate = np.linalg.solve(estimate[0], estimate)
    truth = np.linalg.solve(truth[0], truth)
    estimate_steps = np.linalg.solve(estimate[:-1], estimate[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    translation_error = np.linalg.norm(residual[:, :3, 3], axis=1)[dropped]
    rotation_error = np.degrees(np.asarray([
        np.linalg.norm(_rotation_vector(matrix)) for matrix in residual[:, :3, :3]
    ]))[dropped]
    position_error = np.linalg.norm(
        estimate[:, :3, 3] - truth[:, :3, 3], axis=1
    )
    return {
        "gap_translation_m": summarize(translation_error),
        "gap_rotation_deg": summarize(rotation_error),
        "ATE_m": float(np.sqrt(np.mean(np.square(position_error)))),
    }


development = {
    "04": {
        "root": args.work / "gap_length_sweep/results_corrected",
        "name": "KITTI_04_missing_{missing}",
    },
    "05": {
        "root": args.work / "gap_length_sweep/results_validation/05",
        "name": "KITTI_05_600_missing_{missing}",
    },
    "07": {
        "root": args.work / "gap_length_sweep/results_validation/07",
        "name": "KITTI_07_0_missing_{missing}",
    },
}


def evaluate_root(sequence, root, truth_all):
    frames = np.loadtxt(root / "kept_frames.txt", dtype=int, ndmin=1)
    timestamp = np.loadtxt(root / "timestamps_ns.txt", dtype=np.int64, ndmin=1)
    time_s = (timestamp - timestamp[0]) * 1e-9
    poses = load_poses(
        root / f"published/KITTI_X/OpenVO/model_ep-022/{sequence}.txt"
    )
    corrected, diagnostics = refine_gaps(poses, time_s, 0.1)
    truth = truth_all[frames]
    dropped = np.diff(frames) > 1
    return {
        "gap_duration_s_mean": float(np.diff(time_s)[dropped].mean()),
        "gap_count": int(dropped.sum()),
        "eligible_gap_count": len(diagnostics),
        "rotation_bridge_count": int(sum(item[-1] for item in diagnostics)),
        "observed_openvo": metrics(poses, truth, dropped),
        "translation_guard": metrics(corrected["gap_guard"], truth, dropped),
        "pose_guard_6dof": metrics(corrected["gap_guard_6dof"], truth, dropped),
    }


report = {
    "translation_trigger_periods": 2.5,
    "rotation_bridge_min_deg": 8.0,
    "development": {},
    "holdout_07_700_850": {},
}
for sequence, setting in development.items():
    truth_all = load_poses(
        args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt"
    )
    report["development"][sequence] = {}
    for missing in range(1, 6):
        root = setting["root"] / setting["name"].format(missing=missing)
        report["development"][sequence][str(missing)] = evaluate_root(
            sequence, root, truth_all
        )

truth_07 = load_poses(args.repo / "odom-eval/dataset/kitti/gt_poses/07.txt")
for missing in range(1, 6):
    root = args.work / f"gap_holdout/results/KITTI_07_700_missing_{missing}"
    report["holdout_07_700_850"][str(missing)] = evaluate_root(
        "07", root, truth_07
    )

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
