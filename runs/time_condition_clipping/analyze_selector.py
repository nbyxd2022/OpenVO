"""Evaluate an observable-risk selector between clipped-time and motion-bridge steps."""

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
    trajectory = [first]
    for step in steps:
        trajectory.append(trajectory[-1] @ step)
    return np.stack(trajectory)


def evaluate(steps, first, truth, gap):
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
    }, local


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import refine_gaps  # noqa: E402

settings = {"04": (0, 18), "05": (600, 10), "07": (0, 10)}
thresholds = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30)
report = {"risk": "norm(observed_direct - observed_bridge) / max(1 m, bridge_norm)",
          "thresholds": {}, "sequences": {}}
for threshold in thresholds:
    report["thresholds"][str(threshold)] = {}

for seq, (start, blocks) in settings.items():
    source = args.work / f"roads_gap_patterns/KITTI_{seq}_{start}_{blocks}/burst"
    frames = np.loadtxt(source / "kept_frames.txt", dtype=int, ndmin=1)
    timestamp = np.loadtxt(source / "observed/timestamps_ns.txt", dtype=np.int64, ndmin=1)
    time_s = (timestamp - timestamp[0]) * 1e-9
    gap = np.diff(time_s) >= 0.25
    truth = load_poses(args.repo / f"odom-eval/dataset/kitti/gt_poses/{seq}.txt")[frames]
    observed = load_poses(args.results / seq / f"observed/KITTI_X/OpenVO/model_ep-022/{seq}.txt")
    clipped = load_poses(args.results / seq / f"clip_250ms/KITTI_X/OpenVO/model_ep-022/{seq}.txt")
    bridge = refine_gaps(observed, time_s, 0.1)[0]["gap_guard"]
    observed_steps = np.linalg.solve(observed[:-1], observed[1:])
    clipped_steps = np.linalg.solve(clipped[:-1], clipped[1:])
    bridge_steps = np.linalg.solve(bridge[:-1], bridge[1:])
    truth_aligned = np.linalg.solve(truth[0], truth)
    truth_steps = np.linalg.solve(truth_aligned[:-1], truth_aligned[1:])
    observed_bridge_distance = np.linalg.norm(
        observed_steps[:, :3, 3] - bridge_steps[:, :3, 3], axis=1
    )
    risk = observed_bridge_distance / np.maximum(
        1.0, np.linalg.norm(bridge_steps[:, :3, 3], axis=1)
    )
    _, clipped_error = evaluate(clipped_steps, observed[0], truth, gap)
    _, bridge_error = evaluate(bridge_steps, observed[0], truth, gap)
    seq_report = {
        "gaps": int(gap.sum()),
        "risk_range": [float(risk[gap].min()), float(risk[gap].max())],
        "risk_mean": float(risk[gap].mean()),
        "clipped_better_gaps": int(np.sum((clipped_error < bridge_error) & gap)),
        "bridge_better_gaps": int(np.sum((bridge_error < clipped_error) & gap)),
        "fixed_candidates": {
            "clip_250ms": evaluate(clipped_steps, observed[0], truth, gap)[0],
            "gap_guard": evaluate(bridge_steps, observed[0], truth, gap)[0],
        },
    }
    oracle_steps = observed_steps.copy()
    for i in np.flatnonzero(gap):
        oracle_steps[i] = clipped_steps[i] if clipped_error[i] <= bridge_error[i] else bridge_steps[i]
    seq_report["oracle"] = evaluate(oracle_steps, observed[0], truth, gap)[0]
    report["sequences"][seq] = seq_report
    for threshold in thresholds:
        selected = observed_steps.copy()
        choose_clipped = gap & (risk <= threshold)
        choose_bridge = gap & ~choose_clipped
        selected[choose_clipped] = clipped_steps[choose_clipped]
        selected[choose_bridge] = bridge_steps[choose_bridge]
        metrics = evaluate(selected, observed[0], truth, gap)[0]
        metrics["clipped_count"] = int(choose_clipped.sum())
        metrics["bridge_count"] = int(choose_bridge.sum())
        report["thresholds"][str(threshold)][seq] = metrics

args.output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
