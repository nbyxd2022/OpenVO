"""Evaluate a frozen OpenVO GapGuard configuration on one KITTI window."""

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
parser.add_argument("--seq", required=True)
parser.add_argument("--start", type=int, required=True)
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import _rotation_vector, refine_gaps  # noqa: E402


def metrics(estimate, truth, gap):
    estimate = np.linalg.solve(estimate[0], estimate)
    truth = np.linalg.solve(truth[0], truth)
    estimate_steps = np.linalg.solve(estimate[:-1], estimate[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)[gap]
    rotation = np.degrees(np.asarray([
        np.linalg.norm(_rotation_vector(matrix)) for matrix in residual[:, :3, :3]
    ]))[gap]
    position = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    return {
        "gap_translation_mean_m": float(translation.mean()),
        "gap_translation_p90_m": float(np.quantile(translation, 0.9)),
        "gap_rotation_mean_deg": float(rotation.mean()),
        "gap_rotation_p90_deg": float(np.quantile(rotation, 0.9)),
        "ATE_m": float(np.sqrt(np.mean(np.square(position)))),
    }


truth_all = load_poses(
    args.repo / f"odom-eval/dataset/kitti/gt_poses/{args.seq}.txt"
)
report = {
    "sequence": args.seq,
    "start": args.start,
    "translation_trigger_periods": 2.5,
    "rotation_bridge_min_deg": 8.0,
    "gap_lengths": {},
}
for missing in range(1, 6):
    root = args.results / f"KITTI_{args.seq}_{args.start}_missing_{missing}"
    frames = np.loadtxt(root / "kept_frames.txt", dtype=int, ndmin=1)
    timestamp = np.loadtxt(root / "timestamps_ns.txt", dtype=np.int64, ndmin=1)
    time_s = (timestamp - timestamp[0]) * 1e-9
    observed = load_poses(
        root / f"published/KITTI_X/OpenVO/model_ep-022/{args.seq}.txt"
    )
    corrected, diagnostics = refine_gaps(observed, time_s, 0.1)
    truth = truth_all[frames]
    gap = np.diff(frames) > 1
    report["gap_lengths"][str(missing)] = {
        "gap_duration_s_mean": float(np.diff(time_s)[gap].mean()),
        "gap_count": int(gap.sum()),
        "eligible_gap_count": len(diagnostics),
        "rotation_bridge_count": int(sum(item[-1] for item in diagnostics)),
        "observed_openvo": metrics(observed, truth, gap),
        "translation_guard": metrics(corrected["gap_guard"], truth, gap),
        "pose_guard_6dof": metrics(corrected["gap_guard_6dof"], truth, gap),
    }

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
