"""Evaluate the frozen 0.10 risk gate on the KITTI 07 frames 700--850 holdout."""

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


def rebuild(first, steps):
    result = [first]
    for step in steps:
        result.append(result[-1] @ step)
    return np.stack(result)


def metrics(steps, first, truth, gap):
    estimate = rebuild(first, steps)
    estimate = np.linalg.solve(estimate[0], estimate)
    truth = np.linalg.solve(truth[0], truth)
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, steps)
    local = np.linalg.norm(residual[:, :3, 3], axis=1)
    position = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    return {
        "long_gap_translation_mean_m": float(local[gap].mean()),
        "long_gap_translation_p90_m": float(np.quantile(local[gap], 0.9)),
        "ATE_m": float(np.sqrt(np.mean(position ** 2))),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import refine_gaps  # noqa: E402

truth_all = load_poses(args.repo / "odom-eval/dataset/kitti/gt_poses/07.txt")
report = {"sequence": "07", "start": 700, "risk_threshold": 0.10,
          "max_time_condition_s": 0.25, "gap_lengths": {}}
for missing in range(1, 6):
    observed_root = args.root / f"results/KITTI_07_700_missing_{missing}"
    clipped_root = args.root / f"clipped_results/KITTI_07_700_missing_{missing}"
    frames = np.loadtxt(observed_root / "kept_frames.txt", dtype=int, ndmin=1)
    timestamp = np.loadtxt(observed_root / "timestamps_ns.txt", dtype=np.int64, ndmin=1)
    time_s = (timestamp - timestamp[0]) * 1e-9
    dropped = np.diff(frames) > 1
    eligible = np.diff(time_s) >= 0.25
    observed = load_poses(observed_root / "published/KITTI_X/OpenVO/model_ep-022/07.txt")
    clipped = load_poses(clipped_root / "published/KITTI_X/OpenVO/model_ep-022/07.txt")
    bridge = refine_gaps(observed, time_s, 0.1)[0]["gap_guard"]
    observed_steps = np.linalg.solve(observed[:-1], observed[1:])
    clipped_steps = np.linalg.solve(clipped[:-1], clipped[1:])
    bridge_steps = np.linalg.solve(bridge[:-1], bridge[1:])
    risk = np.linalg.norm(observed_steps[:, :3, 3] - bridge_steps[:, :3, 3], axis=1)
    risk /= np.maximum(1.0, np.linalg.norm(bridge_steps[:, :3, 3], axis=1))
    use_clipped = eligible & (risk <= 0.10)
    use_bridge = eligible & ~use_clipped
    selected = observed_steps.copy()
    selected[use_clipped] = clipped_steps[use_clipped]
    selected[use_bridge] = bridge_steps[use_bridge]
    truth = truth_all[frames]
    report["gap_lengths"][str(missing)] = {
        "gap_duration_s_mean": float(np.diff(time_s)[dropped].mean()),
        "clipped_count": int(use_clipped.sum()),
        "bridge_count": int(use_bridge.sum()),
        "risk_range": [float(risk[dropped].min()), float(risk[dropped].max())],
        "observed": metrics(observed_steps, observed[0], truth, dropped),
        "clip_250ms": metrics(clipped_steps, observed[0], truth, dropped),
        "gap_guard": metrics(bridge_steps, observed[0], truth, dropped),
        "risk_selected": metrics(selected, observed[0], truth, dropped),
    }

args.output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
