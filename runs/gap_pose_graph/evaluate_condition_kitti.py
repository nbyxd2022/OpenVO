"""Evaluate full-sequence dropout conditions with matched sparse ground truth."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


METRICS = (
    "translation_percent",
    "rotation_deg_per_100m",
    "ATE_m",
    "scale_error",
)
IGNORED_DIRECTORIES = {"ground_truth", "kept_frames"}


def encode_results(sequence_results):
    values = np.asarray(list(sequence_results.values()), dtype=float)
    return {
        "sequences": {
            sequence: {
                metric: float(value) for metric, value in zip(METRICS, metrics)
            }
            for sequence, metrics in sequence_results.items()
        },
        "mean_over_sequences": {
            metric: float(value)
            for metric, value in zip(METRICS, values.mean(axis=0))
        },
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--condition-trajectories", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--methods",
    nargs="+",
    help="Evaluate only these method directories; baseline must be included.",
)
args = parser.parse_args()

if args.methods is not None and "baseline" not in args.methods:
    parser.error("--methods must include baseline")

sys.path.insert(0, str(args.repo / "odom-eval"))
from kitti_odometry import KittiEvalOdom  # noqa: E402

conditions = {}
pooled = {}
for condition_root in sorted(path for path in args.condition_trajectories.iterdir()
                             if path.is_dir()):
    truth_root = condition_root / "ground_truth"
    if not truth_root.is_dir():
        raise FileNotFoundError(truth_root)
    truth_sequences = {path.stem for path in truth_root.glob("*.txt")}
    methods = {}
    for method_root in sorted(path for path in condition_root.iterdir()
                              if path.is_dir() and path.name not in IGNORED_DIRECTORIES):
        if args.methods is not None and method_root.name not in args.methods:
            continue
        method_sequences = {path.stem for path in method_root.glob("*.txt")}
        if method_sequences != truth_sequences:
            raise ValueError(
                f"Sequence mismatch for {condition_root.name}/{method_root.name}"
            )
        sequence_results = KittiEvalOdom().eval(
            str(truth_root), str(method_root), alignment=None, seqs=None
        )
        if set(sequence_results) != truth_sequences:
            raise ValueError(
                f"Incomplete evaluation for {condition_root.name}/{method_root.name}"
            )
        encoded = encode_results(sequence_results)
        methods[method_root.name] = encoded
        pooled.setdefault(method_root.name, []).extend(
            encoded["sequences"].values()
        )
    if "baseline" not in methods:
        raise ValueError(f"No baseline for condition {condition_root.name}")
    baseline = methods["baseline"]["mean_over_sequences"]
    for method, values in methods.items():
        values["relative_mean_improvement_vs_baseline"] = {
            metric: float(
                (baseline[metric] - values["mean_over_sequences"][metric])
                / baseline[metric]
            ) if baseline[metric] else None
            for metric in METRICS
        }
    conditions[condition_root.name] = {"methods": methods}

pooled_summary = {}
for method, rows in pooled.items():
    values = np.asarray([[row[metric] for metric in METRICS] for row in rows])
    pooled_summary[method] = {
        "condition_sequence_count": int(len(values)),
        "mean": {
            metric: float(value)
            for metric, value in zip(METRICS, values.mean(axis=0))
        },
    }
baseline = pooled_summary["baseline"]["mean"]
for method, values in pooled_summary.items():
    values["relative_improvement_vs_baseline"] = {
        metric: float((baseline[metric] - values["mean"][metric]) / baseline[metric])
        if baseline[metric] else None
        for metric in METRICS
    }

report = {
    "protocol": {
        "alignment": None,
        "metric": "KITTI-style 100--800 m segments on matched retained frames",
        "caveat": (
            "Sparse trajectories are reindexed after dropping frames. Segment errors "
            "remain distance based; the evaluator's nominal speed field is not used."
        ),
        "condition_weighting": "equal sequence weight within each condition",
        "pooled_weighting": "equal condition-sequence weight",
    },
    "conditions": conditions,
    "pooled_over_condition_sequence": pooled_summary,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps({
    "conditions": len(conditions),
    "pooled_over_condition_sequence": pooled_summary,
}, indent=2))
