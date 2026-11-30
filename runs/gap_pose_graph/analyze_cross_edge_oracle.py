"""Measure the oracle value of frozen OpenVO two-step predictions.

Each cached condition contains independently decoded one-step edges and direct
two-step edges.  This script compares the direct edge with the composition of
the two one-step edges against ground truth.  It reports both the per-edge
oracle lower bound and a trajectory-level oracle in the existing translation
graph: use a direct skip edge only when its translation error is lower than the
composed edge, otherwise insert the composed edge as a neutral constraint.

The oracle uses ground truth and is diagnostic only.  It is not a deployable
method or a result that may be presented as the proposed algorithm.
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


def edge_errors(predicted, truth):
    residual = np.linalg.solve(truth, predicted)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)
    trace = np.trace(residual[:, :3, :3], axis1=1, axis2=2)
    rotation = np.degrees(
        np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    )
    return translation, rotation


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


def summarize_edges(rows):
    if not rows:
        return {"count": 0}
    direct_t = np.asarray([row["direct_translation_m"] for row in rows])
    chain_t = np.asarray([row["chain_translation_m"] for row in rows])
    oracle_t = np.minimum(direct_t, chain_t)
    direct_r = np.asarray([row["direct_rotation_deg"] for row in rows])
    chain_r = np.asarray([row["chain_rotation_deg"] for row in rows])
    oracle_r = np.minimum(direct_r, chain_r)

    def stats(values):
        return {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)),
        }

    return {
        "count": len(rows),
        "direct_translation_m": stats(direct_t),
        "chain_translation_m": stats(chain_t),
        "oracle_translation_m": stats(oracle_t),
        "direct_translation_win_rate": float(np.mean(direct_t < chain_t)),
        "oracle_translation_reduction_vs_chain": float(
            (chain_t.mean() - oracle_t.mean()) / chain_t.mean()
        ) if chain_t.mean() else 0.0,
        "oracle_translation_reduction_vs_direct": float(
            (direct_t.mean() - oracle_t.mean()) / direct_t.mean()
        ) if direct_t.mean() else 0.0,
        "direct_rotation_deg": stats(direct_r),
        "chain_rotation_deg": stats(chain_r),
        "oracle_rotation_deg": stats(oracle_r),
        "direct_rotation_win_rate": float(np.mean(direct_r < chain_r)),
        "oracle_rotation_reduction_vs_chain": float(
            (chain_r.mean() - oracle_r.mean()) / chain_r.mean()
        ) if chain_r.mean() else 0.0,
    }


def summarize_trajectories(rows):
    if not rows:
        return {"count": 0}
    methods = (
        "baseline",
        "current_gated",
        "current_ungated",
        "oracle_gated",
        "oracle_ungated",
        "neutral_ungated",
    )
    baseline = np.asarray([row["ATE_baseline_m"] for row in rows])
    result = {"count": len(rows), "ATE": {}}
    for method in methods:
        values = np.asarray([row[f"ATE_{method}_m"] for row in rows])
        entry = {
            "mean_m": float(values.mean()),
            "median_m": float(np.median(values)),
            "improved_conditions": int(np.sum(values < baseline - 1e-12)),
            "worsened_conditions": int(np.sum(values > baseline + 1e-12)),
        }
        if method != "baseline":
            entry["relative_mean_improvement_vs_baseline"] = float(
                (baseline.mean() - values.mean()) / baseline.mean()
            ) if baseline.mean() else 0.0
        result["ATE"][method] = entry
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--experiment-root", type=Path, required=True)
parser.add_argument("--kitti-root", type=Path, required=True)
parser.add_argument("--truth-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_cycle_graph import refine_cycle_graph  # noqa: E402

edge_rows = []
trajectory_rows = []
trajectory_root = args.output / "condition_trajectories"
cache_paths = sorted(
    (args.experiment_root / "validation").glob(
        "KITTI_*_full_0/mask_*/edges/*_cycle_edges.npz"
    )
)
if not cache_paths:
    raise FileNotFoundError("No cycle-edge caches found")

for cache_path in cache_paths:
    condition_root = cache_path.parents[1]
    condition = condition_root.name
    sequence_root = condition_root.parent
    sequence = sequence_root.name.split("_")[1]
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
    truth_all = load_poses(args.truth_root / f"{sequence}.txt")
    truth = truth_all[kept]
    truth_edges = np.linalg.solve(truth[:-2], truth[2:])
    direct_t, direct_r = edge_errors(direct, truth_edges)
    chain_t, chain_r = edge_errors(chain, truth_edges)
    missing_inside = kept[2:] - kept[:-2] - 2
    regular = missing_inside == 0
    direct_wins = direct_t < chain_t

    for index in range(len(direct)):
        edge_rows.append({
            "sequence": sequence,
            "condition": condition,
            "source_kept_index": index,
            "source_frame": int(kept[index]),
            "middle_frame": int(kept[index + 1]),
            "destination_frame": int(kept[index + 2]),
            "missing_inside": int(missing_inside[index]),
            "regular": bool(regular[index]),
            "direct_translation_m": float(direct_t[index]),
            "chain_translation_m": float(chain_t[index]),
            "oracle_translation_m": float(
                min(direct_t[index], chain_t[index])
            ),
            "direct_translation_wins": bool(direct_wins[index]),
            "direct_rotation_deg": float(direct_r[index]),
            "chain_rotation_deg": float(chain_r[index]),
            "oracle_rotation_deg": float(min(direct_r[index], chain_r[index])),
            "direct_rotation_wins": bool(direct_r[index] < chain_r[index]),
        })

    baseline = accumulate(adjacent)
    times_all = np.loadtxt(
        args.kitti_root / f"sequences/{sequence}/times.txt", ndmin=1
    )
    timestamps = times_all[kept] - times_all[kept[0]]
    current_gated, current_gated_diag = refine_cycle_graph(
        baseline, direct, timestamps, nominal_period=0.1
    )
    current_ungated, _ = refine_cycle_graph(
        baseline,
        direct,
        timestamps,
        nominal_period=0.1,
        coherence_threshold=1e-12,
    )
    oracle_skip = direct.copy()
    oracle_skip[~direct_wins] = chain[~direct_wins]
    oracle_gated, oracle_gated_diag = refine_cycle_graph(
        baseline, oracle_skip, timestamps, nominal_period=0.1
    )
    oracle_ungated, _ = refine_cycle_graph(
        baseline,
        oracle_skip,
        timestamps,
        nominal_period=0.1,
        coherence_threshold=1e-12,
    )
    neutral_ungated, _ = refine_cycle_graph(
        baseline,
        chain,
        timestamps,
        nominal_period=0.1,
        coherence_threshold=1e-12,
    )
    variants = {
        "baseline": baseline,
        "current_gated": current_gated,
        "current_ungated": current_ungated,
        "oracle_gated": oracle_gated,
        "oracle_ungated": oracle_ungated,
        "neutral_ungated": neutral_ungated,
    }
    row = {
        "sequence": sequence,
        "condition": condition,
        "frames": len(kept),
        "regular_skip_edges": int(regular.sum()),
        "gap_skip_edges": int((~regular).sum()),
        "regular_direct_translation_win_rate": float(
            np.mean(direct_wins[regular])
        ) if regular.any() else None,
        "current_graph_accepted": bool(current_gated_diag["accepted"]),
        "oracle_graph_accepted": bool(oracle_gated_diag["accepted"]),
        "truth_path_m": path_length(truth),
    }
    for name, poses in variants.items():
        row[f"ATE_{name}_m"] = ate(poses, truth)
        row[f"path_{name}_m"] = path_length(poses)
    trajectory_rows.append(row)

    output_condition = trajectory_root / condition
    for name, poses in {"ground_truth": truth, **variants}.items():
        method_root = output_condition / name
        method_root.mkdir(parents=True, exist_ok=True)
        np.savetxt(method_root / f"{sequence}.txt", poses[:, :3].reshape(-1, 12))

args.output.mkdir(parents=True, exist_ok=True)
with (args.output / "edges.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(edge_rows[0]))
    writer.writeheader()
    writer.writerows(edge_rows)
with (args.output / "trajectories.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(trajectory_rows[0]))
    writer.writeheader()
    writer.writerows(trajectory_rows)

by_sequence_edges = defaultdict(list)
by_sequence_trajectories = defaultdict(list)
for row in edge_rows:
    by_sequence_edges[row["sequence"]].append(row)
for row in trajectory_rows:
    by_sequence_trajectories[row["sequence"]].append(row)
report = {
    "protocol": {
        "diagnostic_only": True,
        "oracle_uses_ground_truth": True,
        "candidate_direct": "independently decoded OpenVO i->i+2 edge",
        "candidate_chain": "composition of decoded i->i+1 and i+1->i+2 edges",
        "trajectory_oracle": (
            "use direct skip translation only when its local translation error "
            "is lower; otherwise use the composed skip as a neutral constraint"
        ),
        "graph_rotations": "unchanged from the adjacent-chain baseline",
        "conditions": len(trajectory_rows),
    },
    "edges": {
        "all": summarize_edges(edge_rows),
        "regular": summarize_edges([row for row in edge_rows if row["regular"]]),
        "contains_gap": summarize_edges([
            row for row in edge_rows if not row["regular"]
        ]),
        "by_sequence_regular": {
            sequence: summarize_edges([
                row for row in rows if row["regular"]
            ])
            for sequence, rows in sorted(by_sequence_edges.items())
        },
    },
    "trajectories": {
        "overall": summarize_trajectories(trajectory_rows),
        "by_sequence": {
            sequence: summarize_trajectories(rows)
            for sequence, rows in sorted(by_sequence_trajectories.items())
        },
    },
}
(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
