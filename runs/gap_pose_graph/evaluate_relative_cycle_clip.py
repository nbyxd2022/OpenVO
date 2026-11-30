"""Evaluate a dimensionless trust region for OpenVO skip-edge corrections.

The current translation graph treats a direct i->i+2 prediction as a strong
measurement even when it disagrees substantially with the adjacent chain.  This
diagnostic clips the cycle translation (direct minus composed) to a fixed
fraction of the composed translation magnitude before graph optimization.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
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
    error = np.linalg.norm(
        estimate[:, :3, 3] - reference[:, :3, 3], axis=1
    )
    return float(np.sqrt(np.mean(np.square(error))))


def path_length(poses):
    return float(
        np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()
    )


def clip_cycle_translation(direct, chain, max_relative_cycle):
    clipped = direct.copy()
    cycle = direct[:, :3, 3] - chain[:, :3, 3]
    cycle_norm = np.linalg.norm(cycle, axis=1)
    chain_norm = np.linalg.norm(chain[:, :3, 3], axis=1)
    limit = max_relative_cycle * chain_norm
    scale = np.minimum(1.0, limit / np.maximum(cycle_norm, 1e-12))
    clipped[:, :3, 3] = chain[:, :3, 3] + scale[:, None] * cycle
    return clipped, scale


def summarize(rows, methods):
    baseline = np.asarray([row["ATE_baseline_m"] for row in rows])
    result = {"count": len(rows), "ATE": {}}
    for method in methods:
        values = np.asarray([row[f"ATE_{method}_m"] for row in rows])
        entry = {
            "mean_m": float(values.mean()),
            "median_m": float(np.median(values)),
            "improved": int(np.sum(values < baseline - 1e-12)),
            "worsened": int(np.sum(values > baseline + 1e-12)),
        }
        if method != "baseline":
            entry["relative_mean_improvement_vs_baseline"] = float(
                (baseline.mean() - values.mean()) / baseline.mean()
            )
        result["ATE"][method] = entry
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--experiment-root", type=Path, required=True)
parser.add_argument("--kitti-root", type=Path, required=True)
parser.add_argument("--truth-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--caps", type=float, nargs="+", default=[0.025, 0.05, 0.075, 0.10]
)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_cycle_graph import refine_cycle_graph  # noqa: E402
from refine_gap_translation import refine_gaps  # noqa: E402


def cap_name(value):
    return f"clip_{int(round(value * 1000)):03d}"


caps = sorted(set(args.caps))
if any(not np.isfinite(value) or value <= 0 for value in caps):
    raise ValueError("All caps must be finite and positive")
graph_methods = [f"{cap_name(value)}_graph" for value in caps]
combined_methods = [f"{cap_name(value)}_combined" for value in caps]
methods = [
    "baseline",
    "local",
    "current_graph",
    "current_combined",
    *graph_methods,
    *combined_methods,
]
rows = []
trajectory_root = args.output / "condition_trajectories"
cache_paths = sorted(
    (args.experiment_root / "validation").glob(
        "KITTI_*_full_0/mask_*/edges/*_cycle_edges.npz"
    )
)
if not cache_paths:
    raise FileNotFoundError("No cycle-edge caches found")

for completed, cache_path in enumerate(cache_paths, start=1):
    condition_root = cache_path.parents[1]
    condition = condition_root.name
    sequence = condition_root.parent.name.split("_")[1]
    with np.load(cache_path) as cache:
        pair_indices = cache["pair_indices"].copy()
        predicted = cache["predicted_edges"].copy()
        kept = cache["kept_frames"].astype(int)
    lookup = {
        (int(source), int(destination)): transform
        for (source, destination, _, _), transform
        in zip(pair_indices, predicted)
    }
    adjacent = np.asarray([
        lookup[(index, index + 1)] for index in range(len(kept) - 1)
    ])
    direct = np.asarray([
        lookup[(index, index + 2)] for index in range(len(kept) - 2)
    ])
    chain = adjacent[:-1] @ adjacent[1:]
    baseline = accumulate(adjacent)
    truth_all = load_poses(args.truth_root / f"{sequence}.txt")
    truth = truth_all[kept]
    times_all = np.loadtxt(
        args.kitti_root / f"sequences/{sequence}/times.txt", ndmin=1
    )
    timestamps = times_all[kept] - times_all[kept[0]]

    current_graph, current_diagnostics = refine_cycle_graph(
        baseline, direct, timestamps, nominal_period=0.1
    )
    local_variants, _ = refine_gaps(
        baseline, timestamps, nominal_period=0.1, recovery_s=0.5
    )
    current_combined_variants, _ = refine_gaps(
        current_graph, timestamps, nominal_period=0.1, recovery_s=0.5
    )
    variants = {
        "baseline": baseline,
        "local": local_variants["gap_guard_reanchored"],
        "current_graph": current_graph,
        "current_combined": current_combined_variants["gap_guard_reanchored"],
    }
    diagnostics = {}
    for cap in caps:
        name = cap_name(cap)
        clipped, scale = clip_cycle_translation(direct, chain, cap)
        graph, graph_diagnostics = refine_cycle_graph(
            baseline, clipped, timestamps, nominal_period=0.1
        )
        combined, _ = refine_gaps(
            graph, timestamps, nominal_period=0.1, recovery_s=0.5
        )
        variants[f"{name}_graph"] = graph
        variants[f"{name}_combined"] = combined["gap_guard_reanchored"]
        diagnostics[name] = {
            "graph_accepted": bool(graph_diagnostics["accepted"]),
            "clipped_fraction": float(np.mean(scale < 1.0 - 1e-12)),
            "mean_retained_cycle_fraction": float(scale.mean()),
        }

    row = {
        "sequence": sequence,
        "condition": condition,
        "frames": len(kept),
        "truth_path_m": path_length(truth),
        "current_graph_accepted": bool(current_diagnostics["accepted"]),
        "clip_diagnostics": diagnostics,
    }
    for name, poses in variants.items():
        row[f"ATE_{name}_m"] = ate(poses, truth)
        row[f"path_{name}_m"] = path_length(poses)
    rows.append(row)

    output_condition = trajectory_root / condition
    for name, poses in {"ground_truth": truth, **variants}.items():
        method_root = output_condition / name
        method_root.mkdir(parents=True, exist_ok=True)
        np.savetxt(method_root / f"{sequence}.txt", poses[:, :3].reshape(-1, 12))
    print(json.dumps({
        "completed": completed,
        "total": len(cache_paths),
        "sequence": sequence,
        "condition": condition,
    }), flush=True)

args.output.mkdir(parents=True, exist_ok=True)
csv_rows = []
for row in rows:
    flat = {key: value for key, value in row.items() if key != "clip_diagnostics"}
    for name, values in row["clip_diagnostics"].items():
        for key, value in values.items():
            flat[f"{name}_{key}"] = value
    csv_rows.append(flat)
with (args.output / "trajectories.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)

by_sequence = defaultdict(list)
for row in rows:
    by_sequence[row["sequence"]].append(row)
report = {
    "protocol": {
        "caps": caps,
        "cap_definition": (
            "norm(direct_translation - chain_translation) <= "
            "cap * norm(chain_translation)"
        ),
        "graph_gate": "unchanged cycle-coherence gate",
        "graph_rotations": "unchanged from adjacent-chain baseline",
        "gap_refinement": "existing gap_guard_reanchored with recovery_s=0.5",
        "conditions": len(rows),
    },
    "overall": summarize(rows, methods),
    "by_sequence": {
        sequence: summarize(sequence_rows, methods)
        for sequence, sequence_rows in sorted(by_sequence.items())
    },
}
(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
