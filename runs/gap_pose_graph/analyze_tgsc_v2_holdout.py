"""Analyze preregistered TGSC-V2 holdout masks with frozen statistics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


METHODS = ("baseline", "scale_consistent", "tgsc_v2")
METRIC_LABELS = {
    "translation_percent": "t_rel (%)",
    "rotation_deg_per_100m": "r_rel (deg/100m)",
    "ATE_m": "ATE (m)",
    "scale_error": "scale error",
}


def fmt(value, percent=False):
    if value is None:
        return "n/a"
    return f"{value:.2%}" if percent else f"{value:.4f}"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--clean-metrics", type=Path, required=True)
parser.add_argument("--dropout-metrics", type=Path, required=True)
parser.add_argument("--condition-trajectories", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--expected-manifest-sha256", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
parser.add_argument("--bootstrap-seed", type=int, default=20271201)
args = parser.parse_args()

actual_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
if actual_hash != args.expected_manifest_sha256.lower():
    raise ValueError(
        f"Manifest hash mismatch: expected {args.expected_manifest_sha256}, "
        f"found {actual_hash}"
    )

sys.path.insert(0, str(args.repo / "src"))
from full_dropout_analysis import (  # noqa: E402
    METRICS,
    collect_gap_records,
    degradation_comparison,
    extract_metric_cubes,
    gap_condition_matrices,
    gap_length_summary,
    hierarchical_paired_summary,
)

clean_report = json.loads(args.clean_metrics.read_text())
dropout_report = json.loads(args.dropout_metrics.read_text())
sequences, conditions, dropout = extract_metric_cubes(dropout_report, METHODS)
if len(sequences) != 11 or len(conditions) != 5:
    raise ValueError(
        f"Frozen protocol requires 11 sequences and 5 masks, got "
        f"{len(sequences)} and {len(conditions)}"
    )

# With no timestamp gaps, TGSC-V2 and V1 scale-consistent refinement select
# the same graph/baseline input.  The archived clean result is therefore the
# exact clean counterpart for both methods.
clean_source = {
    "baseline": "baseline",
    "scale_consistent": "scale_consistent",
    "tgsc_v2": "scale_consistent",
}
clean = {
    method: {
        metric: np.asarray([
            clean_report[clean_source[method]]["sequences"][sequence][metric]
            for sequence in sequences
        ], dtype=float)
        for metric in METRICS
    }
    for method in METHODS
}

rng = np.random.default_rng(args.bootstrap_seed)
paired_vs_baseline = {
    method: {
        metric: hierarchical_paired_summary(
            dropout["baseline"][metric],
            dropout[method][metric],
            rng,
            args.bootstrap_repetitions,
        )
        for metric in METRICS
    }
    for method in METHODS
}
paired_v2_vs_v1 = {
    metric: hierarchical_paired_summary(
        dropout["scale_consistent"][metric],
        dropout["tgsc_v2"][metric],
        rng,
        args.bootstrap_repetitions,
    )
    for metric in METRICS
}
degradation = {
    method: {
        metric: degradation_comparison(
            clean["baseline"][metric],
            dropout["baseline"][metric],
            clean[method][metric],
            dropout[method][metric],
            rng,
            args.bootstrap_repetitions,
        )
        for metric in METRICS
    }
    for method in METHODS
}

gap_records = collect_gap_records(args.condition_trajectories, METHODS)
gap_by_length = gap_length_summary(gap_records, METHODS)
gap_paired = {}
for method in METHODS:
    gap_paired[method] = {}
    for error in ("translation_m", "rotation_deg"):
        gap_sequences, gap_conditions, baseline_matrix = gap_condition_matrices(
            gap_records, "baseline", error
        )
        method_sequences, method_conditions, method_matrix = gap_condition_matrices(
            gap_records, method, error
        )
        if gap_sequences != method_sequences or gap_conditions != method_conditions:
            raise ValueError(f"Gap matrices do not align for {method}/{error}")
        gap_paired[method][error] = hierarchical_paired_summary(
            baseline_matrix,
            method_matrix,
            rng,
            args.bootstrap_repetitions,
        )

per_sequence = []
for sequence_index, sequence in enumerate(sequences):
    row = {"sequence": sequence}
    for method in METHODS:
        value = float(dropout[method]["translation_percent"][sequence_index].mean())
        row[f"{method}_t_rel_percent"] = value
        row[f"{method}_ATE_m"] = float(
            dropout[method]["ATE_m"][sequence_index].mean()
        )
    baseline = row["baseline_t_rel_percent"]
    row["v2_t_rel_gain_vs_baseline"] = (baseline - row["tgsc_v2_t_rel_percent"]) / baseline
    v1 = row["scale_consistent_t_rel_percent"]
    row["v2_t_rel_gain_vs_v1"] = (v1 - row["tgsc_v2_t_rel_percent"]) / v1
    per_sequence.append(row)

v2_t = paired_vs_baseline["tgsc_v2"]["translation_percent"]
v2_r = paired_vs_baseline["tgsc_v2"]["rotation_deg_per_100m"]
v2_ate = paired_vs_baseline["tgsc_v2"]["ATE_m"]
v2_scale = paired_vs_baseline["tgsc_v2"]["scale_error"]
v2_gap_t = gap_paired["tgsc_v2"]["translation_m"]
v2_gap_r = gap_paired["tgsc_v2"]["rotation_deg"]
decision = {
    "primary_claim_supported": bool(
        v2_t["mean_improvement_95ci"][0] > 0
        and v2_ate["mean_improvement_95ci"][0] > 0
        and v2_r["mean_improvement"] >= 0
        and v2_scale["mean_improvement"] >= 0
        and v2_t["sequence_win_tie_loss"][0] >= 6
    ),
    "short_gap_claim_supported": bool(
        v2_gap_t["mean_improvement_95ci"][0] > 0
        and v2_gap_r["mean_improvement_95ci"][0] > 0
    ),
    "v2_beats_v1_t_rel": bool(
        paired_v2_vs_v1["translation_percent"]["mean_improvement_95ci"][0] > 0
    ),
}

summary = {
    "protocol": {
        "manifest_sha256": actual_hash,
        "manifest_base_seed": json.loads(args.manifest.read_text())["protocol"][
            "base_seed"
        ],
        "sequences": sequences,
        "conditions": conditions,
        "methods": METHODS,
        "clean_mapping": clean_source,
        "bootstrap": "paired hierarchical sequence-then-mask resampling",
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_seed": args.bootstrap_seed,
        "parameters_frozen_before_inference": True,
    },
    "paired_vs_baseline": paired_vs_baseline,
    "paired_v2_vs_v1": paired_v2_vs_v1,
    "clean_to_dropout_degradation": degradation,
    "gap_paired_vs_baseline": gap_paired,
    "decision": decision,
}

args.output.mkdir(parents=True, exist_ok=True)
(args.output / "summary.json").write_text(json.dumps(summary, indent=2))
write_csv(args.output / "per_sequence.csv", per_sequence)
write_csv(args.output / "gap_by_length.csv", gap_by_length)

lines = [
    "# TGSC-V2 preregistered holdout analysis",
    "",
    f"Manifest SHA-256: `{actual_hash}`.",
    "",
    "| Method | t_rel | gain vs baseline (95% CI) | r_rel | ATE | scale error | seq W/T/L |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for method in METHODS:
    t = paired_vs_baseline[method]["translation_percent"]
    r = paired_vs_baseline[method]["rotation_deg_per_100m"]
    ate_value = paired_vs_baseline[method]["ATE_m"]
    scale = paired_vs_baseline[method]["scale_error"]
    lines.append(
        f"| {method} | {t['method_mean']:.4f}% | "
        f"{fmt(t['relative_reduction_of_mean'], True)} "
        f"[{fmt(t['relative_reduction_95ci'][0], True)}, "
        f"{fmt(t['relative_reduction_95ci'][1], True)}] | "
        f"{r['method_mean']:.4f} | {ate_value['method_mean']:.4f} m | "
        f"{scale['method_mean']:.4f} | "
        f"{'/'.join(map(str, t['sequence_win_tie_loss']))} |"
    )
lines.extend([
    "",
    "## Frozen decisions",
    "",
    f"- Primary dropout claim: **{decision['primary_claim_supported']}**.",
    f"- Short-gap claim: **{decision['short_gap_claim_supported']}**.",
    f"- V2 beats V1 in t_rel with positive 95% CI: "
    f"**{decision['v2_beats_v1_t_rel']}**.",
    "",
    "Ground truth is used only by this offline evaluator, never by TGSC-V2.",
])
(args.output / "report.md").write_text("\n".join(lines))
print(json.dumps({
    "output": str(args.output),
    "manifest_sha256": actual_hash,
    "decision": decision,
}, indent=2))
