"""Evaluate a robust multi-scale translation-consistency safety gate.

The gate measures the median normalized translation-cycle residual on regular
two-step spans.  If direct two-step predictions disagree with their adjacent
chains by more than the frozen threshold, global graph corrections are rejected
and the adjacent-chain trajectory is retained.  Gap-local refinement remains
active regardless of this global decision.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def ate(poses, truth):
    estimate = np.linalg.solve(poses[0], poses)
    reference = np.linalg.solve(truth[0], truth)
    error = np.linalg.norm(
        estimate[:, :3, 3] - reference[:, :3, 3], axis=1
    )
    return float(np.sqrt(np.mean(np.square(error))))


def normalized_cycle_median(cache_path):
    with np.load(cache_path) as cache:
        pairs = cache["pair_indices"]
        predicted = cache["predicted_edges"]
        kept = cache["kept_frames"].astype(int)
    lookup = {
        (int(source), int(destination)): transform
        for (source, destination, _, _), transform in zip(pairs, predicted)
    }
    adjacent = np.asarray([
        lookup[(index, index + 1)] for index in range(len(kept) - 1)
    ])
    direct = np.asarray([
        lookup[(index, index + 2)] for index in range(len(kept) - 2)
    ])
    chain = adjacent[:-1] @ adjacent[1:]
    regular = kept[2:] - kept[:-2] == 2
    chain_translation = chain[regular, :3, 3]
    direct_translation = direct[regular, :3, 3]
    chain_norm = np.linalg.norm(chain_translation, axis=1)
    usable = chain_norm > 1e-6
    if usable.sum() < 8:
        return None, int(usable.sum())
    residual = np.linalg.norm(
        direct_translation[usable] - chain_translation[usable], axis=1
    ) / chain_norm[usable]
    return float(np.median(residual)), int(usable.sum())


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
parser.add_argument("--experiment-root", type=Path, required=True)
parser.add_argument("--source-trajectories", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--threshold", type=float, default=0.10)
args = parser.parse_args()
if not np.isfinite(args.threshold) or args.threshold <= 0:
    raise ValueError("threshold must be finite and positive")

methods = (
    "baseline",
    "local",
    "current_graph",
    "current_combined",
    "scale_gate_graph",
    "scale_gate_combined",
)
rows = []
trajectory_root = args.output / "condition_trajectories"
for condition_root in sorted(
    path for path in args.source_trajectories.glob("mask_*") if path.is_dir()
):
    condition = condition_root.name
    sequences = sorted(path.stem for path in (condition_root / "ground_truth").glob("*.txt"))
    for sequence in sequences:
        cache_path = (
            args.experiment_root
            / "validation"
            / f"KITTI_{sequence}_full_0"
            / condition
            / "edges"
            / f"{sequence}_cycle_edges.npz"
        )
        score, edge_count = normalized_cycle_median(cache_path)
        accepted = score is not None and score <= args.threshold
        truth = load_poses(condition_root / "ground_truth" / f"{sequence}.txt")
        baseline = load_poses(condition_root / "baseline" / f"{sequence}.txt")
        local = load_poses(condition_root / "local" / f"{sequence}.txt")
        current_graph = load_poses(
            condition_root / "gated_graph" / f"{sequence}.txt"
        )
        current_combined = load_poses(
            condition_root / "combined" / f"{sequence}.txt"
        )
        variants = {
            "baseline": baseline,
            "local": local,
            "current_graph": current_graph,
            "current_combined": current_combined,
            "scale_gate_graph": current_graph if accepted else baseline,
            "scale_gate_combined": current_combined if accepted else local,
        }
        row = {
            "sequence": sequence,
            "condition": condition,
            "regular_edges": edge_count,
            "normalized_cycle_median": score,
            "threshold": args.threshold,
            "scale_gate_accepted": bool(accepted),
        }
        for name, poses in variants.items():
            row[f"ATE_{name}_m"] = ate(poses, truth)
        rows.append(row)

        output_condition = trajectory_root / condition
        for name, poses in {"ground_truth": truth, **variants}.items():
            method_root = output_condition / name
            method_root.mkdir(parents=True, exist_ok=True)
            np.savetxt(
                method_root / f"{sequence}.txt", poses[:, :3].reshape(-1, 12)
            )

args.output.mkdir(parents=True, exist_ok=True)
with (args.output / "conditions.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

by_sequence = defaultdict(list)
for row in rows:
    by_sequence[row["sequence"]].append(row)
report = {
    "protocol": {
        "score": (
            "median(||t_direct - t_chain|| / ||t_chain||) over regular "
            "two-step spans"
        ),
        "threshold": args.threshold,
        "threshold_interpretation": "reject global corrections above 10% median disagreement",
        "fallback_graph": "adjacent-chain baseline",
        "fallback_combined": "existing local gap_guard_reanchored",
        "uses_ground_truth_for_decision": False,
        "conditions": len(rows),
    },
    "accepted": int(sum(row["scale_gate_accepted"] for row in rows)),
    "rejected": int(sum(not row["scale_gate_accepted"] for row in rows)),
    "overall": summarize(rows, methods),
    "by_sequence": {
        sequence: summarize(sequence_rows, methods)
        for sequence, sequence_rows in sorted(by_sequence.items())
    },
    "score_by_sequence": {
        sequence: {
            "min": float(min(row["normalized_cycle_median"] for row in sequence_rows)),
            "mean": float(np.mean([
                row["normalized_cycle_median"] for row in sequence_rows
            ])),
            "max": float(max(row["normalized_cycle_median"] for row in sequence_rows)),
            "accepted": int(sum(row["scale_gate_accepted"] for row in sequence_rows)),
        }
        for sequence, sequence_rows in sorted(by_sequence.items())
    },
}
(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
