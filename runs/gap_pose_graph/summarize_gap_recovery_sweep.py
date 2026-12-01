"""Summarize global and gap-local metrics from the V2 recovery sweep."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def relative_reduction(reference, value):
    return (reference - value) / reference if reference else None


def fmt(value, percent=False):
    if value is None:
        return "n/a"
    return f"{value:.2%}" if percent else f"{value:.4f}"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--condition-trajectories", type=Path, required=True)
parser.add_argument("--metrics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
parser.add_argument("--bootstrap-seed", type=int, default=20271201)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from full_dropout_analysis import (  # noqa: E402
    collect_gap_records,
    extract_metric_cubes,
    gap_length_summary,
    hierarchical_paired_summary,
)

metrics = json.loads(args.metrics.read_text())
pooled = metrics["pooled_over_condition_sequence"]
methods = tuple(sorted(pooled))
if "baseline" not in methods:
    raise ValueError("Sweep metrics do not contain baseline")
gap_records = collect_gap_records(args.condition_trajectories, methods)
gap_rows = gap_length_summary(gap_records, methods)
gap_all = {
    row["method"]: row for row in gap_rows if row["missing_frames"] == "all"
}
if set(gap_all) != set(methods):
    raise ValueError("Gap summary and global metrics methods do not match")

baseline = pooled["baseline"]["mean"]
baseline_gap = gap_all["baseline"]
sequences, conditions, cubes = extract_metric_cubes(metrics, methods)
rng = np.random.default_rng(args.bootstrap_seed)
paired = {
    method: {
        metric: hierarchical_paired_summary(
            cubes["baseline"][metric],
            cubes[method][metric],
            rng,
            args.bootstrap_repetitions,
        )
        for metric in (
            "translation_percent",
            "rotation_deg_per_100m",
            "ATE_m",
            "scale_error",
        )
    }
    for method in methods
}
rows = []
for method in methods:
    values = pooled[method]["mean"]
    gap = gap_all[method]
    by_sequence = {}
    for condition in metrics["conditions"].values():
        for sequence, sequence_values in condition["methods"][method]["sequences"].items():
            by_sequence.setdefault(sequence, []).append(
                sequence_values["translation_percent"]
            )
    base_by_sequence = {}
    for condition in metrics["conditions"].values():
        for sequence, sequence_values in condition["methods"]["baseline"]["sequences"].items():
            base_by_sequence.setdefault(sequence, []).append(
                sequence_values["translation_percent"]
            )
    sequence_means = {key: float(np.mean(value)) for key, value in by_sequence.items()}
    base_means = {
        key: float(np.mean(value)) for key, value in base_by_sequence.items()
    }
    wins = sum(sequence_means[key] < base_means[key] for key in sequence_means)
    losses = sum(sequence_means[key] > base_means[key] for key in sequence_means)
    rows.append({
        "method": method,
        "translation_percent": values["translation_percent"],
        "translation_gain": relative_reduction(
            baseline["translation_percent"], values["translation_percent"]
        ),
        "rotation_deg_per_100m": values["rotation_deg_per_100m"],
        "ATE_m": values["ATE_m"],
        "ATE_gain": relative_reduction(baseline["ATE_m"], values["ATE_m"]),
        "scale_error": values["scale_error"],
        "sequence_wins": wins,
        "sequence_losses": losses,
        "gap_translation_m": gap["gap_translation_m_mean"],
        "gap_translation_gain": gap["gap_translation_m_relative_reduction"],
        "recovery_translation_m": gap["recovery_translation_m_mean"],
        "recovery_translation_gain": relative_reduction(
            baseline_gap["recovery_translation_m_mean"],
            gap["recovery_translation_m_mean"],
        ),
        "gap_rotation_deg": gap["gap_rotation_deg_mean"],
        "gap_rotation_gain": gap["gap_rotation_deg_relative_reduction"],
        "recovery_rotation_deg": gap["recovery_rotation_deg_mean"],
        "recovery_rotation_gain": relative_reduction(
            baseline_gap["recovery_rotation_deg_mean"],
            gap["recovery_rotation_deg_mean"],
        ),
    })

rows.sort(key=lambda row: row["translation_percent"])
args.output.mkdir(parents=True, exist_ok=True)
with (args.output / "sweep.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(args.output / "summary.json").write_text(json.dumps({"rows": rows}, indent=2))
(args.output / "paired_bootstrap.json").write_text(json.dumps({
    "protocol": {
        "sequences": sequences,
        "conditions": conditions,
        "repetitions": args.bootstrap_repetitions,
        "seed": args.bootstrap_seed,
        "resampling": "paired hierarchical sequence-then-mask bootstrap",
    },
    "methods": paired,
}, indent=2))

lines = [
    "# Gap recovery V2 development sweep",
    "",
    "This is a development-set mechanism sweep, not a held-out final result.",
    "",
    "| method | t_rel | gain | ATE | gain | gap t gain | recovery t gain | W/L |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for row in rows:
    lines.append(
        f"| {row['method']} | {fmt(row['translation_percent'])}% | "
        f"{fmt(row['translation_gain'], True)} | {fmt(row['ATE_m'])} m | "
        f"{fmt(row['ATE_gain'], True)} | {fmt(row['gap_translation_gain'], True)} | "
        f"{fmt(row['recovery_translation_gain'], True)} | "
        f"{row['sequence_wins']}/{row['sequence_losses']} |"
    )
best_translation = paired[rows[0]["method"]]["translation_percent"]
lines.extend([
    "",
    f"Best method t_rel relative-gain 95% CI: "
    f"[{fmt(best_translation['relative_reduction_95ci'][0], True)}, "
    f"{fmt(best_translation['relative_reduction_95ci'][1], True)}].",
    f"Condition W/T/L: {best_translation['condition_win_tie_loss']}; "
    f"sequence W/T/L: {best_translation['sequence_win_tie_loss']}.",
])
(args.output / "report.md").write_text("\n".join(lines))
print(json.dumps({
    "output": str(args.output),
    "best": rows[0],
    "best_translation_bootstrap": best_translation,
}, indent=2))
