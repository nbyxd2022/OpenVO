"""Render clean and optional dropout KITTI JSON metrics as a compact Markdown report."""

import argparse
import json
from pathlib import Path


METRICS = (
    ("translation_percent", "t_rel (%)"),
    ("rotation_deg_per_100m", "r_rel (deg/100m)"),
    ("ATE_m", "ATE (m)"),
    ("scale_error", "scale error"),
)
PRIMARY_METHODS = (
    "baseline",
    "local",
    "gated_graph",
    "combined",
    "scale_consistent",
    "directional_graph",
    "directional_combined",
)


def format_gain(reference, value):
    if not reference:
        return "n/a"
    return f"{100.0 * (reference - value) / reference:+.2f}%"


def format_value(value):
    return f"{value:.4f}"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--clean", type=Path, required=True)
parser.add_argument("--dropout", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

clean = json.loads(args.clean.read_text())
if "baseline" not in clean:
    raise ValueError("Clean metrics contain no baseline")
methods = [method for method in PRIMARY_METHODS if method in clean]
methods.extend(sorted(set(clean) - set(methods)))
baseline = clean["baseline"]["mean_over_sequences"]

lines = [
    "# Full KITTI 00--10 evaluation",
    "",
    "No trajectory alignment or scale fitting is applied. Lower is better.",
    "",
    "## Clean sequences",
    "",
    "| Method | t_rel (%) | gain | r_rel (deg/100m) | gain | ATE (m) | gain |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for method in methods:
    values = clean[method]["mean_over_sequences"]
    lines.append(
        f"| {method} | {format_value(values['translation_percent'])} | "
        f"{format_gain(baseline['translation_percent'], values['translation_percent'])} | "
        f"{format_value(values['rotation_deg_per_100m'])} | "
        f"{format_gain(baseline['rotation_deg_per_100m'], values['rotation_deg_per_100m'])} | "
        f"{format_value(values['ATE_m'])} | "
        f"{format_gain(baseline['ATE_m'], values['ATE_m'])} |"
    )

if "scale_consistent" in clean:
    lines.extend([
        "",
        "### Scale-consistent method by sequence",
        "",
        "| Sequence | baseline t_rel | method t_rel | gain | baseline ATE | method ATE | gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    base_sequences = clean["baseline"]["sequences"]
    method_sequences = clean["scale_consistent"]["sequences"]
    for sequence in sorted(base_sequences):
        base = base_sequences[sequence]
        method = method_sequences[sequence]
        lines.append(
            f"| {sequence} | {base['translation_percent']:.4f} | "
            f"{method['translation_percent']:.4f} | "
            f"{format_gain(base['translation_percent'], method['translation_percent'])} | "
            f"{base['ATE_m']:.4f} | {method['ATE_m']:.4f} | "
            f"{format_gain(base['ATE_m'], method['ATE_m'])} |"
        )

if args.dropout is not None:
    dropout = json.loads(args.dropout.read_text())
    pooled = dropout["pooled_over_condition_sequence"]
    if "baseline" not in pooled:
        raise ValueError("Dropout metrics contain no baseline")
    base = pooled["baseline"]["mean"]
    dropout_methods = [method for method in methods if method in pooled]
    lines.extend([
        "",
        "## Irregular block dropout",
        "",
        "The table pools condition-sequence pairs with equal weight.",
        "",
        "| Method | t_rel (%) | gain | r_rel (deg/100m) | gain | ATE (m) | gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for method in dropout_methods:
        values = pooled[method]["mean"]
        lines.append(
            f"| {method} | {values['translation_percent']:.4f} | "
            f"{format_gain(base['translation_percent'], values['translation_percent'])} | "
            f"{values['rotation_deg_per_100m']:.4f} | "
            f"{format_gain(base['rotation_deg_per_100m'], values['rotation_deg_per_100m'])} | "
            f"{values['ATE_m']:.4f} | "
            f"{format_gain(base['ATE_m'], values['ATE_m'])} |"
        )

lines.extend([
    "",
    "## Interpretation rule",
    "",
    "The main method is accepted as a global improvement only if it improves mean "
    "KITTI translation error without a material rotation regression and does not "
    "concentrate its gain in a small subset of sequences. ATE is reported as a "
    "secondary drift diagnostic, not used alone to claim KITTI superiority.",
    "",
])
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text("\n".join(lines))
print(args.output)
