"""Create frozen statistical tables for the full-KITTI dropout experiment."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--clean-metrics", type=Path, required=True)
parser.add_argument("--dropout-metrics", type=Path, required=True)
parser.add_argument("--validation-report", type=Path, required=True)
parser.add_argument("--condition-trajectories", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
parser.add_argument("--bootstrap-seed", type=int, default=731993)
parser.add_argument("--skip-plots", action="store_true")
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from full_dropout_analysis import (  # noqa: E402
    METRICS,
    PRIMARY_METHODS,
    collect_gap_records,
    degradation_comparison,
    extract_clean_arrays,
    extract_metric_cubes,
    gap_condition_matrices,
    gap_length_summary,
    hierarchical_paired_summary,
)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_gain(value):
    return "n/a" if value is None else f"{100.0 * value:+.2f}%"


clean_report = json.loads(args.clean_metrics.read_text())
dropout_report = json.loads(args.dropout_metrics.read_text())
validation_report = json.loads(args.validation_report.read_text())
methods = tuple(method for method in PRIMARY_METHODS if method in clean_report)
if methods != PRIMARY_METHODS:
    raise ValueError(f"Expected all primary methods, found {methods}")
sequences, conditions, dropout = extract_metric_cubes(dropout_report, methods)
if len(sequences) != 11 or len(conditions) != 5:
    raise ValueError(
        f"Frozen protocol requires 11 sequences and 5 masks, got "
        f"{len(sequences)} and {len(conditions)}"
    )
clean = extract_clean_arrays(clean_report, sequences, methods)
rng = np.random.default_rng(args.bootstrap_seed)

summary = {
    "protocol": {
        "sequences": sequences,
        "conditions": conditions,
        "methods": methods,
        "bootstrap": "paired hierarchical sequence-then-mask resampling",
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_seed": args.bootstrap_seed,
        "positive_improvement": "baseline error minus method error",
        "parameters_frozen": True,
    },
    "methods": {},
    "gap_local": {},
    "diagnostics": {},
}

ablation_rows = []
per_sequence_rows = []
baseline_method = "baseline"
for method in methods:
    method_summary = {"clean": {}, "dropout": {}, "degradation": {}}
    for metric in METRICS:
        method_summary["clean"][metric] = hierarchical_paired_summary(
            clean[baseline_method][metric][:, None],
            clean[method][metric][:, None],
            rng,
            args.bootstrap_repetitions,
        )
        method_summary["dropout"][metric] = hierarchical_paired_summary(
            dropout[baseline_method][metric],
            dropout[method][metric],
            rng,
            args.bootstrap_repetitions,
        )
        method_summary["degradation"][metric] = degradation_comparison(
            clean[baseline_method][metric],
            dropout[baseline_method][metric],
            clean[method][metric],
            dropout[method][metric],
            rng,
            args.bootstrap_repetitions,
        )
    summary["methods"][method] = method_summary
    clean_t = method_summary["clean"]["translation_percent"]
    dropout_t = method_summary["dropout"]["translation_percent"]
    dropout_r = method_summary["dropout"]["rotation_deg_per_100m"]
    degradation = method_summary["degradation"]["translation_percent"]
    ablation_rows.append({
        "method": method,
        "clean_t_rel_percent": clean_t["method_mean"],
        "clean_t_rel_gain": clean_t["relative_reduction_of_mean"],
        "dropout_t_rel_percent": dropout_t["method_mean"],
        "dropout_t_rel_gain": dropout_t["relative_reduction_of_mean"],
        "dropout_t_rel_gain_ci_low": dropout_t["relative_reduction_95ci"][0],
        "dropout_t_rel_gain_ci_high": dropout_t["relative_reduction_95ci"][1],
        "dropout_r_rel_deg_per_100m": dropout_r["method_mean"],
        "dropout_ATE_m": method_summary["dropout"]["ATE_m"]["method_mean"],
        "dropout_scale_error": method_summary["dropout"]["scale_error"]["method_mean"],
        "t_rel_degradation": degradation["method_relative_degradation"],
        "t_rel_degradation_advantage": degradation["degradation_advantage"],
        "sequence_wins": dropout_t["sequence_win_tie_loss"][0],
        "sequence_ties": dropout_t["sequence_win_tie_loss"][1],
        "sequence_losses": dropout_t["sequence_win_tie_loss"][2],
    })
    for sequence_index, sequence in enumerate(sequences):
        base_dropout = dropout[baseline_method]["translation_percent"][sequence_index].mean()
        method_dropout = dropout[method]["translation_percent"][sequence_index].mean()
        per_sequence_rows.append({
            "sequence": sequence,
            "method": method,
            "clean_t_rel_percent": clean[method]["translation_percent"][sequence_index],
            "dropout_t_rel_percent": method_dropout,
            "dropout_t_rel_gain": (
                (base_dropout - method_dropout) / base_dropout if base_dropout else None
            ),
            "clean_ATE_m": clean[method]["ATE_m"][sequence_index],
            "dropout_ATE_m": dropout[method]["ATE_m"][sequence_index].mean(),
        })

gap_records = collect_gap_records(args.condition_trajectories, methods)
gap_rows = gap_length_summary(gap_records, methods)
summary["gap_local"]["gap_count"] = len(gap_records)
summary["gap_local"]["by_length"] = gap_rows
for method in methods:
    summary["gap_local"].setdefault("paired", {})[method] = {}
    for error in ("translation_m", "rotation_deg"):
        gap_sequences, gap_conditions, baseline_matrix = gap_condition_matrices(
            gap_records, baseline_method, error
        )
        method_sequences, method_conditions, method_matrix = gap_condition_matrices(
            gap_records, method, error
        )
        if gap_sequences != method_sequences or gap_conditions != method_conditions:
            raise ValueError(f"Gap matrices do not align for {method}/{error}")
        summary["gap_local"]["paired"][method][error] = hierarchical_paired_summary(
            baseline_matrix,
            method_matrix,
            rng,
            args.bootstrap_repetitions,
        )

validation_rows = validation_report.get("rows", [])
if len(validation_rows) != 55:
    raise ValueError(f"Expected 55 validation rows, found {len(validation_rows)}")
summary["diagnostics"] = {
    "graph_accepted": int(sum(row["graph_accepted"] for row in validation_rows)),
    "graph_rejected": int(sum(not row["graph_accepted"] for row in validation_rows)),
    "local_bridges": int(sum(row["local_bridge_count"] for row in validation_rows)),
    "combined_bridges": int(sum(row["combined_bridge_count"] for row in validation_rows)),
    "scale_risk_fallbacks": int(sum(
        row.get("scale_risk_fallback", False) for row in validation_rows
    )),
    "scale_graph_uses": int(sum(
        row.get("scale_selected_mode")
        == "scale_consistent_graph_plus_gap_reanchor"
        for row in validation_rows
    )),
}

main = "scale_consistent"
clean_t = summary["methods"][main]["clean"]["translation_percent"]
dropout_t = summary["methods"][main]["dropout"]["translation_percent"]
clean_r = summary["methods"][main]["clean"]["rotation_deg_per_100m"]
dropout_r = summary["methods"][main]["dropout"]["rotation_deg_per_100m"]
degradation = summary["methods"][main]["degradation"]["translation_percent"]
gap_t = summary["gap_local"]["paired"][main]["translation_m"]
gap_r = summary["gap_local"]["paired"][main]["rotation_deg"]
clean_r_regression = -clean_r["relative_reduction_of_mean"]
dropout_r_regression = -dropout_r["relative_reduction_of_mean"]
dropout_ci_positive = dropout_t["mean_improvement_95ci"][0] > 0
failure_count_increased = False  # complete metric files require every trajectory
decision = {
    "global_improvement": bool(
        clean_t["mean_improvement"] > 0
        and dropout_ci_positive
        and clean_r_regression <= 0.05
        and dropout_r_regression <= 0.05
        and dropout_t["sequence_win_tie_loss"][0] >= 6
        and not failure_count_increased
    ),
    "dropout_robustness": bool(
        dropout_t["mean_improvement"] > 0
        and degradation["degradation_advantage"] > 0
        and dropout_ci_positive
        and dropout_r_regression <= 0.05
        and not failure_count_increased
    ),
    "short_term_gap_robustness": bool(
        gap_t["mean_improvement_95ci"][0] > 0
        and gap_r["mean_improvement_95ci"][0] > 0
    ),
    "clean_rotation_relative_regression": clean_r_regression,
    "dropout_rotation_relative_regression": dropout_r_regression,
    "failure_count_increased": failure_count_increased,
    "rule_source": "docs/comparison-experiment-protocol.md v1.1",
}
if decision["global_improvement"]:
    decision["supported_claim"] = "global improvement"
elif decision["dropout_robustness"]:
    decision["supported_claim"] = "dropout robustness"
elif decision["short_term_gap_robustness"]:
    decision["supported_claim"] = "short-term gap robustness"
else:
    decision["supported_claim"] = "no primary claim supported"
summary["decision"] = decision

args.output.mkdir(parents=True, exist_ok=True)
(args.output / "summary.json").write_text(json.dumps(summary, indent=2))
write_csv(args.output / "ablation.csv", ablation_rows)
write_csv(args.output / "per_sequence.csv", per_sequence_rows)
write_csv(args.output / "gap_by_length.csv", gap_rows)

lines = [
    "# Full KITTI irregular-dropout analysis",
    "",
    "All parameters and masks were frozen before this analysis. Positive gain means lower error.",
    "",
    f"## {len(methods)}-method ablation",
    "",
    "| Method | Clean t_rel | Dropout t_rel | Dropout gain (95% CI) | Dropout r_rel | Dropout ATE | Seq. W/T/L |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for row in ablation_rows:
    lines.append(
        f"| {row['method']} | {row['clean_t_rel_percent']:.3f}% | "
        f"{row['dropout_t_rel_percent']:.3f}% | "
        f"{format_gain(row['dropout_t_rel_gain'])} "
        f"[{format_gain(row['dropout_t_rel_gain_ci_low'])}, "
        f"{format_gain(row['dropout_t_rel_gain_ci_high'])}] | "
        f"{row['dropout_r_rel_deg_per_100m']:.3f} | "
        f"{row['dropout_ATE_m']:.3f} m | "
        f"{row['sequence_wins']}/{row['sequence_ties']}/{row['sequence_losses']} |"
    )
lines.extend([
    "",
    "## Complete method",
    "",
    f"- Clean t_rel change: {format_gain(clean_t['relative_reduction_of_mean'])}.",
    f"- Dropout t_rel change: {format_gain(dropout_t['relative_reduction_of_mean'])}, "
    f"95% CI [{format_gain(dropout_t['relative_reduction_95ci'][0])}, "
    f"{format_gain(dropout_t['relative_reduction_95ci'][1])}].",
    f"- Baseline clean-to-dropout degradation: {format_gain(degradation['baseline_relative_degradation'])}.",
    f"- Method clean-to-dropout degradation: {format_gain(degradation['method_relative_degradation'])}.",
    f"- Gap translation change: {format_gain(gap_t['relative_reduction_of_mean'])}.",
    f"- Gap rotation change: {format_gain(gap_r['relative_reduction_of_mean'])}.",
    f"- Frozen decision: **{decision['supported_claim']}**.",
    "",
    "## Diagnostics",
    "",
    f"- Gap transitions evaluated: {len(gap_records)}.",
    f"- Graph accepted/rejected: {summary['diagnostics']['graph_accepted']}/"
    f"{summary['diagnostics']['graph_rejected']}.",
    f"- Local/combined bridges: {summary['diagnostics']['local_bridges']}/"
    f"{summary['diagnostics']['combined_bridges']}.",
    f"- Scale-consistency graph uses/fallbacks: "
    f"{summary['diagnostics']['scale_graph_uses']}/"
    f"{summary['diagnostics']['scale_risk_fallbacks']}.",
    "",
])
(args.output / "report.md").write_text("\n".join(lines))
if not args.skip_plots:
    subprocess.run([
        sys.executable,
        str(args.repo / "runs/gap_pose_graph/plot_full_dropout.py"),
        "--analysis", str(args.output),
    ], check=True)
print(json.dumps({
    "output": str(args.output),
    "gap_count": len(gap_records),
    "decision": decision,
}, indent=2))
