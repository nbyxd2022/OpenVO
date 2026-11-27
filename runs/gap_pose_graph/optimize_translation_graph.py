"""Optimize global positions from frozen OpenVO adjacent and skip edges.

This deliberately starts with the smallest pose-graph component that can affect
ATE: rotations remain equal to the adjacent OpenVO chain, while node positions
are solved globally by weighted least squares.  Skip edges that span a dropped
frame are excluded using only observed frame identifiers/timestamps.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def accumulate(edges):
    poses = [np.eye(4)]
    for edge in edges:
        poses.append(poses[-1] @ edge)
    return np.asarray(poses)


def ate(poses, truth):
    estimate = np.linalg.solve(poses[0], poses)
    reference = np.linalg.solve(truth[0], truth)
    error = np.linalg.norm(estimate[:, :3, 3] - reference[:, :3, 3], axis=1)
    return float(np.sqrt(np.mean(np.square(error))))


def path_length(poses):
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())


def solve_positions(initial, measurements, skip_weight, robust_scale=None):
    node_count = len(initial)
    coefficients = []
    targets = []
    base_weights = []
    for source, destination, transform, is_skip in measurements:
        row = np.zeros(node_count - 1)
        if source:
            row[source - 1] = -1.0
        row[destination - 1] = 1.0
        coefficients.append(row)
        # Relative translations live in the source camera coordinates.
        targets.append(initial[source, :3, :3] @ transform[:3, 3])
        base_weights.append(skip_weight if is_skip else 1.0)

    coefficients = np.asarray(coefficients)
    targets = np.asarray(targets)
    base_weights = np.asarray(base_weights)
    weights = base_weights.copy()
    solution = None
    iterations = 1 if robust_scale is None else 8
    for _ in range(iterations):
        root = np.sqrt(weights)[:, None]
        solution = np.linalg.lstsq(
            coefficients * root, targets * root, rcond=None
        )[0]
        if robust_scale is not None:
            residual = np.linalg.norm(coefficients @ solution - targets, axis=1)
            # Cauchy IRLS.  Adjacent and skip constraints use the same robust
            # scale but retain their distinct base information weights.
            weights = base_weights / (1.0 + np.square(residual / robust_scale))

    result = initial.copy()
    result[0, :3, 3] = 0.0
    result[1:, :3, 3] = solution
    residual = np.linalg.norm(coefficients @ solution - targets, axis=1)
    return result, residual


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--edges", type=Path, required=True)
parser.add_argument("--truth", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--initial-trajectory",
    type=Path,
    help="Optional published batch-16 adjacent chain to preserve as the baseline",
)
parser.add_argument(
    "--weights",
    type=float,
    nargs="+",
    default=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
)
parser.add_argument(
    "--skip-strides", type=int, nargs="+", default=(2,), choices=(2, 3, 4)
)
parser.add_argument(
    "--robust-scales", type=float, nargs="*", default=(0.05, 0.1, 0.2)
)
parser.add_argument(
    "--calibrations",
    nargs="+",
    default=("none", "median_norm", "least_squares"),
    choices=("none", "median_norm", "least_squares"),
    help="Truth-free skip-translation calibration against the adjacent chain",
)
args = parser.parse_args()

cache = np.load(args.edges)
pair_indices = cache["pair_indices"]
predicted = cache["predicted_edges"]
kept = cache["kept_frames"].astype(int)
if len(pair_indices) != len(predicted):
    raise ValueError("Cached edge metadata and predictions do not align")

lookup = {
    (int(source), int(destination)): transform
    for (source, destination, _, _), transform in zip(pair_indices, predicted)
}
independent_adjacent = np.asarray(
    [lookup[(index, index + 1)] for index in range(len(kept) - 1)]
)
if args.initial_trajectory is None:
    adjacent = independent_adjacent
    initial = accumulate(adjacent)
    initial_protocol = "independent_one_step"
else:
    initial = load_poses(args.initial_trajectory)
    if len(initial) != len(kept):
        raise ValueError("Initial trajectory and cached frame count do not match")
    initial = np.linalg.solve(initial[0], initial)
    adjacent = np.linalg.solve(initial[:-1], initial[1:])
    initial_protocol = "published_batch16"
truth = load_poses(args.truth)[kept]

adjacent_measurements = [
    (index, index + 1, lookup[(index, index + 1)], False)
    for index in range(len(kept) - 1)
]
skip_counts = {}
skip_candidates = {}
calibration_scales = {}
for stride in args.skip_strides:
    candidates = []
    direct_translations = []
    chain_translations = []
    for source in range(len(kept) - stride):
        destination = source + stride
        # Exact original-frame spacing means this edge crosses no missing frame.
        if kept[destination] - kept[source] != stride:
            continue
        direct = lookup[(source, destination)]
        chain = np.eye(4)
        for index in range(source, destination):
            chain = chain @ adjacent[index]
        candidates.append((source, destination, direct))
        direct_translations.append(direct[:3, 3])
        chain_translations.append(chain[:3, 3])
    direct_translations = np.asarray(direct_translations)
    chain_translations = np.asarray(chain_translations)
    direct_norm = np.linalg.norm(direct_translations, axis=1)
    chain_norm = np.linalg.norm(chain_translations, axis=1)
    valid = direct_norm > 1e-6
    median_norm = float(np.median(chain_norm[valid] / direct_norm[valid]))
    least_squares = float(
        np.sum(direct_translations * chain_translations)
        / np.sum(np.square(direct_translations))
    )
    skip_candidates[stride] = candidates
    skip_counts[str(stride)] = len(candidates)
    calibration_scales[str(stride)] = {
        "none": 1.0,
        "median_norm": median_norm,
        "least_squares": least_squares,
    }

report = {
    "sequence": args.truth.stem,
    "frames": int(len(kept)),
    "initial_protocol": initial_protocol,
    "skip_strides": args.skip_strides,
    "skip_edge_counts": skip_counts,
    "calibration_scales": calibration_scales,
    "initial": {
        "ATE_m": ate(initial, truth),
        "path_m": path_length(initial),
    },
    "truth_path_m": path_length(truth),
    "sweep": [],
}

robust_options = [None] + list(args.robust_scales)
best = None
best_trajectory = None
for calibration in args.calibrations:
    measurements = list(adjacent_measurements)
    for stride, candidates in skip_candidates.items():
        scale = calibration_scales[str(stride)][calibration]
        for source, destination, direct in candidates:
            calibrated = direct.copy()
            calibrated[:3, 3] *= scale
            measurements.append((source, destination, calibrated, True))
    for weight in args.weights:
        for robust_scale in robust_options:
            trajectory, residual = solve_positions(
                initial, measurements, weight, robust_scale
            )
            entry = {
                "calibration": calibration,
                "skip_weight": weight,
                "robust_scale_m": robust_scale,
                "ATE_m": ate(trajectory, truth),
                "path_m": path_length(trajectory),
                "constraint_residual_mean_m": float(residual.mean()),
                "constraint_residual_p90_m": float(np.quantile(residual, 0.9)),
            }
            report["sweep"].append(entry)
            if best is None or entry["ATE_m"] < best["ATE_m"]:
                best = entry
                best_trajectory = trajectory

report["best"] = best
args.output.mkdir(parents=True, exist_ok=True)
(args.output / f"{args.truth.stem}_translation_graph.json").write_text(
    json.dumps(report, indent=2)
)
np.savetxt(
    args.output / f"{args.truth.stem}_translation_graph_best.txt",
    best_trajectory[:, :3].reshape(-1, 12),
)
print(json.dumps(report, indent=2), flush=True)
