"""Combine fixed-parameter graph reports with mask-clustered uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired_summary(rows, rng, repetitions):
    baseline = np.asarray([row["ATE_baseline_m"] for row in rows], dtype=float)
    refined = np.asarray([row["ATE_gated_m"] for row in rows], dtype=float)
    delta = baseline - refined
    mask_ids = np.asarray(sorted({row["mask_id"] for row in rows}), dtype=int)
    by_mask = {
        mask_id: np.asarray([
            row["ATE_baseline_m"] - row["ATE_gated_m"]
            for row in rows
            if row["mask_id"] == mask_id
        ])
        for mask_id in mask_ids
    }
    bootstrapped = np.empty(repetitions)
    for index in range(repetitions):
        sampled_masks = rng.choice(mask_ids, size=len(mask_ids), replace=True)
        bootstrapped[index] = np.concatenate([
            by_mask[mask_id] for mask_id in sampled_masks
        ]).mean()
    tolerance = 1e-12
    return {
        "count": len(rows),
        "mask_count": len(mask_ids),
        "ATE_baseline_mean_m": float(baseline.mean()),
        "ATE_gated_mean_m": float(refined.mean()),
        "mean_improvement_m": float(delta.mean()),
        "relative_reduction_of_mean": float(delta.mean() / baseline.mean()),
        "mean_sample_improvement_percent": float(
            np.mean(100.0 * delta / baseline)
        ),
        "mean_improvement_95ci_m_mask_bootstrap": [
            float(np.quantile(bootstrapped, 0.025)),
            float(np.quantile(bootstrapped, 0.975)),
        ],
        "improved": int(np.sum(delta > tolerance)),
        "unchanged": int(np.sum(np.abs(delta) <= tolerance)),
        "worsened": int(np.sum(delta < -tolerance)),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reports", type=Path, nargs="+")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=731993)
parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
args = parser.parse_args()

rows = []
methods = []
for report_path in args.reports:
    report = json.loads(report_path.read_text())
    rows.extend(report["rows"])
    methods.append(report["method"])
if not rows:
    raise ValueError("No validation rows found")
if any(method != methods[0] for method in methods[1:]):
    raise ValueError("Reports use different fixed method configurations")
keys = [(row["mask_id"], row["sequence"]) for row in rows]
if len(keys) != len(set(keys)):
    raise ValueError("Duplicate mask/sequence rows across reports")

rng = np.random.default_rng(args.seed)
summary = {
    "method": methods[0],
    "overall": paired_summary(rows, rng, args.bootstrap_repetitions),
    "by_sequence": {},
    "rows": sorted(rows, key=lambda row: (row["mask_id"], row["sequence"])),
}
for sequence in sorted({row["sequence"] for row in rows}):
    selected = [row for row in rows if row["sequence"] == sequence]
    summary["by_sequence"][sequence] = paired_summary(
        selected, rng, args.bootstrap_repetitions
    )

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
