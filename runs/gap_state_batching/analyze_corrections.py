"""Evaluate motion bridging and context-spread uncertainty for batching policies."""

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


def evaluate(estimate, truth, gap):
    estimate = np.linalg.solve(estimate[0], estimate)
    truth = np.linalg.solve(truth[0], truth)
    steps = np.linalg.solve(estimate[:-1], estimate[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, steps)
    local = np.linalg.norm(residual[:, :3, 3], axis=1)
    position = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    return {
        "long_gap_translation_mean_m": float(local[gap].mean()),
        "long_gap_translation_p90_m": float(np.quantile(local[gap], 0.9)),
        "ATE_m": float(np.sqrt(np.mean(position ** 2))),
    }, local


def ranks(values):
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=float)
    result[order] = np.arange(len(values), dtype=float)
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import refine_gaps  # noqa: E402

settings = {"04": (0, 18), "05": (600, 10), "07": (0, 10)}
report = {"sequences": {}}
pooled_spread = []
pooled_error = []
pooled_direct_bridge = []
for seq, (start, blocks) in settings.items():
    source = args.work / f"roads_gap_patterns/KITTI_{seq}_{start}_{blocks}/burst"
    frames = np.loadtxt(source / "kept_frames.txt", dtype=int, ndmin=1)
    timestamp = np.loadtxt(source / "observed/timestamps_ns.txt", dtype=np.int64, ndmin=1)
    time_s = (timestamp - timestamp[0]) * 1e-9
    gap = np.diff(time_s) >= 0.25
    truth = load_poses(args.repo / f"odom-eval/dataset/kitti/gt_poses/{seq}.txt")[frames]
    policies = {}
    sequence_report = {"policies": {}}
    for policy in ("fixed", "gap_end", "gap_start"):
        path = args.results / seq / policy / f"KITTI_X/OpenVO/model_ep-022/{seq}.txt"
        trajectory = load_poses(path)
        policies[policy] = trajectory
        baseline_metrics, _ = evaluate(trajectory, truth, gap)
        corrected, diagnostics = refine_gaps(trajectory, time_s, 0.1)
        policy_report = {"direct": baseline_metrics, "eligible_gaps": len(diagnostics)}
        for name, candidate in corrected.items():
            policy_report[name] = evaluate(candidate, truth, gap)[0]
        sequence_report["policies"][policy] = policy_report

    fixed = policies["fixed"]
    fixed_steps = np.linalg.solve(fixed[:-1], fixed[1:])
    fixed_corrected = refine_gaps(fixed, time_s, 0.1)[0]["two_sided"]
    bridge_steps = np.linalg.solve(fixed_corrected[:-1], fixed_corrected[1:])
    truth_aligned = np.linalg.solve(truth[0], truth)
    truth_steps = np.linalg.solve(truth_aligned[:-1], truth_aligned[1:])
    direct_residual = np.linalg.solve(truth_steps, fixed_steps)
    direct_error = np.linalg.norm(direct_residual[:, :3, 3], axis=1)
    translations = []
    for policy in ("fixed", "gap_end", "gap_start"):
        trajectory = policies[policy]
        steps = np.linalg.solve(trajectory[:-1], trajectory[1:])
        transformed = []
        for i, translation in enumerate(steps[:, :3, 3]):
            rotation_map = fixed[i, :3, :3].T @ trajectory[i, :3, :3]
            transformed.append(rotation_map @ translation)
        translations.append(transformed)
    translations = np.asarray(translations)
    center = translations.mean(axis=0)
    spread = np.sqrt(np.mean(np.sum((translations - center) ** 2, axis=2), axis=0))
    direct_bridge = np.linalg.norm(fixed_steps[:, :3, 3] - bridge_steps[:, :3, 3], axis=1)
    x = spread[gap]
    y = direct_error[gap]
    z = direct_bridge[gap]
    sequence_report["uncertainty"] = {
        "context_spread_mean_m": float(x.mean()),
        "direct_bridge_disagreement_mean_m": float(z.mean()),
        "context_spread_error_pearson": float(np.corrcoef(x, y)[0, 1]),
        "context_spread_error_spearman": float(np.corrcoef(ranks(x), ranks(y))[0, 1]),
        "direct_bridge_error_pearson": float(np.corrcoef(z, y)[0, 1]),
        "direct_bridge_error_spearman": float(np.corrcoef(ranks(z), ranks(y))[0, 1]),
    }
    pooled_spread.extend(x.tolist())
    pooled_error.extend(y.tolist())
    pooled_direct_bridge.extend(z.tolist())
    report["sequences"][seq] = sequence_report

pooled_spread = np.asarray(pooled_spread)
pooled_error = np.asarray(pooled_error)
pooled_direct_bridge = np.asarray(pooled_direct_bridge)
report["pooled_uncertainty"] = {
    "gaps": len(pooled_error),
    "context_spread_error_pearson": float(np.corrcoef(pooled_spread, pooled_error)[0, 1]),
    "context_spread_error_spearman": float(np.corrcoef(ranks(pooled_spread), ranks(pooled_error))[0, 1]),
    "direct_bridge_error_pearson": float(np.corrcoef(pooled_direct_bridge, pooled_error)[0, 1]),
    "direct_bridge_error_spearman": float(np.corrcoef(ranks(pooled_direct_bridge), ranks(pooled_error))[0, 1]),
}
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
